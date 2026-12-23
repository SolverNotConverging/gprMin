"""Resident RK4 and dyadic multirate Adams–Bashforth for triangular DGTD."""

from functools import partial

import numpy as np

from .backends import OpenMP
from .rk4 import RK_A, RK_B, RK_C


class _Rows:
    """A group of Maxwell and auxiliary equations evaluated at a common rate."""

    def __init__(self, backend, matrix, state, ids=None, stride=1):
        self.ids, self.stride = ids, stride
        self.matrix = matrix if ids is None else matrix[ids]
        size = self.matrix.shape[0]
        self.bias, self.rhs = backend.zeros(size), backend.zeros(size)
        self.inject = None
        if isinstance(backend, OpenMP):
            m = self.matrix
            if max(m.nnz, *m.shape) > np.iinfo(np.int32).max:
                raise ValueError("DGTD planar operator exceeds 32-bit index range")
            self.evaluate = partial(
                backend.kernels.planar_rhs,
                backend.threads,
                m.indptr,
                m.indices,
                m.data,
                state,
                self.bias,
                self.rhs,
            )
        else:
            self.evaluate = backend.matrix(self.matrix, state, self.rhs, bias=self.bias)
        if ids is not None:
            args = (
                backend.buffer(ids),
                state,
                self.rhs,
                backend.zeros(size),
                backend.zeros(size),
                stride,
            )
            if isinstance(backend, OpenMP):
                self.update = partial(backend.kernels.planar_ab, backend.threads, *args)
            else:
                self.update = backend.ab_kernel("planar_ab", size, "PPPPPiid", *args)

    def refresh(self, forcing, time):
        if forcing is not None:
            values = forcing if self.ids is None else forcing[self.ids]
            if isinstance(self.bias, np.ndarray):
                self.bias[:] = values
            else:
                self.bias.set(values)
        self.evaluate()
        if self.inject is not None:
            self.inject(time)


class PlanarStepper:
    """Advance the coupled field and auxiliary state on a single backend.

    Each AB tier evaluates synchronized donor states at its own step times.
    The fine updates integrate that tier's quadratic rate polynomial over
    successive subintervals. Their sum is exactly the ordinary AB3 increment.
    """

    def __init__(self, backend, system, sources, plan, *, lines=None):
        self.system, self.sources = system, sources
        self.state = backend.zeros(system.size)
        self.drive = np.zeros(system.size) if sources else None
        self.dt, self.ticks = plan.dt, plan.ticks
        self.tick = 0
        self.rk = _Rows(backend, system.matrix, self.state)
        self.stage = backend.integrator(self.state, backend.zeros(system.size), self.rk.rhs)
        self.tiers = []
        if plan.strides is not None:
            stride = plan.strides[system.owners]
            for step in np.unique(stride):
                ids = np.flatnonzero(stride == step).astype(np.int32)
                self.tiers.append(_Rows(backend, system.matrix, self.state, ids, int(step)))
        if lines and lines.loads:
            for rows in (self.rk, *self.tiers):
                rows.inject = lines.bind(backend, system.op, rows)

    def fields(self):
        op = self.system.op
        state = self.state if isinstance(self.state, np.ndarray) else self.state.get()
        return state[: op.size].reshape(op.k, op.n, 3)

    def step(self):
        for _ in range(self.ticks):
            time = self.tick * self.dt
            startup = self.tick < 2 * self.ticks
            if self.tiers:
                if self.sources:
                    self.system.drive(self.drive, self.sources, time)
                # All rows due on this tick must see the same state.
                for tier in self.tiers:
                    if self.tick % tier.stride == 0:
                        tier.refresh(self.drive, time)
                for tier in self.tiers:
                    tier.update(self.tick % tier.stride, 0.0 if startup else self.dt)
            if not self.tiers or startup:
                for a, b, c in zip(RK_A, RK_B, RK_C):
                    stage_time = time + c * self.dt
                    if self.sources:
                        self.system.drive(self.drive, self.sources, stage_time)
                    self.rk.refresh(self.drive, stage_time)
                    self.stage(a, b, self.dt)
            self.tick += 1
