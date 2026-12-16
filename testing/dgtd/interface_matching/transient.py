"""Causal pulse spot check with a finite stack of tetrahedra and a staggered Yee line.

No radiation impedance or reference reflection enters this experiment. First
march the finite stack with a unit trace impulse. Convolution with that impulse
is an exact way to reuse its time steps across the four interface experiments.
"""

import argparse
from itertools import product
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import fftconvolve

from .bloch_check import projection
from .modal import Wave, oblique, variants
from .sweep import cases, digest, write_json


def stack(wave, phase, sample):
    """Mass-normalized Faraday matrix blocks, from left to right into the DG side."""
    base, cy, cz, trace, j, *_ = oblique.unit_cell(wave.p)
    c = base.astype(complex)
    for value, block in zip(phase, (cy, cz)):
        c += np.exp(1j * value) * block + np.exp(-1j * value) * block.T
    left, right = np.split(trace, 2)
    # The two external planes touch disjoint tetrahedra. Reorder to put
    # all trace rows at the ends for small, contiguous neighbor products.
    a, b = (np.flatnonzero(t.any(axis=0)) for t in (left, right))
    middle = np.setdiff1d(np.arange(len(c)), np.r_[a, b])
    if len(a) + len(b) + len(middle) != len(c):
        raise ArithmeticError("Incompatible cube traces")
    order = np.r_[a, middle, b]
    r = wave.r
    local = -r * c[np.ix_(order, order)]
    left, right = left[:, a], right[:, b]
    forward = (r / 2) * (right.T @ j @ left)
    # Open chain on the far end. The imposed electric trace and the
    # interior magnetic trace replace the centered flux on the near end.
    face = (r / 2) * (left.T @ j @ left)
    drive = -np.sqrt(r) * (left.T @ j @ sample)
    return local, forward, face, drive


def impulse(blocks, h, depth, steps, xp=np, progress=None):
    """Stagger each full Faraday and Ampere shear by h/2, starting from rest."""
    local, forward, boundary, drive = blocks
    a = forward.shape[1]
    b = forward.shape[0]
    field = xp.zeros((len(local), 2 * depth), dtype=complex)
    magnetic = field.copy()
    response = xp.empty((steps, 2, 2), dtype=complex)
    base, ahead, face = [xp.asarray(h * matrix, dtype=complex) for matrix in blocks[:3]]
    back = xp.ascontiguousarray(ahead.T.conj())
    pickup = xp.asarray(drive.conj().T)
    magnetic[:a, :2] = xp.asarray(h * drive)

    def curl(src, sign):
        # The interior is Hermitian. Only the skew block on the driven
        # surface changes sign in the adjoint.
        rate = base @ src
        rate[-b:, :-2] += ahead @ src[:a, 2:]
        rate[:a, 2:] += back @ src[-b:, :-2]
        rate[:a, :2] += sign * (face @ src[:a, :2])
        return rate

    for i in range(steps):
        response[i] = pickup @ magnetic[:a, :2]
        field -= curl(magnetic, -1)
        magnetic += curl(field, 1)
        if progress and ((i + 1) % 1200 == 0 or i + 1 == steps):
            progress(i + 1, response[i])
    return response if xp is np else xp.asnumpy(response)


def advance_port(kernel, rows, n, h, alpha, q):
    """March the shared edge driven by one slow impulse. Return the dual readout.

    A unit impulse of J gives v=I/M. For K=(I-alpha F F*)J the correction
    is one extra edge field alpha/(h M C) on the first magnetic shear.
    The causal DG convolution is split into completed and current blocks.
    """
    c, m, r, _ = rows[0]
    count = len(kernel)
    identity = np.eye(2)
    stiffness = identity / m + np.diag([0.0, q**2 * r])
    gram = kernel[0] / h
    readout = np.empty((count // n, 2, 2), dtype=complex)
    readout[0] = (1 / m - 2 * alpha / (c * m**2)) * identity + (alpha / (c * m)) ** 2 * (
        stiffness + gram
    )
    integral = np.zeros((2, 2), complex)
    edge = np.zeros((count + 1, 2, 2), complex)
    drive = np.empty_like(kernel)
    block = 512
    for start in range(0, count, block):
        end = min(count, start + block)
        past = np.zeros((end - start, 2, 2), complex)
        if start:
            for j in range(2):
                history = fftconvolve(
                    kernel[:end, :, j, None],
                    drive[:start, None, j, :],
                    axes=0,
                )
                past += history[start:end]
        for i in range(start, end):
            drive[i] = edge[i]
            if i == 0:
                drive[i] += alpha / (m * c * h) * identity
            load = past[i - start] + np.einsum(
                "ijk,ikl->jl", kernel[: i - start + 1], drive[start : i + 1][::-1]
            )
            integral += h * drive[i]
            edge[i + 1] = edge[i] + (h / c) * (identity / m - stiffness @ integral - load)
            if i and i % n == 0:
                v = (identity - integral + (h / 2) * drive[i]) / m
                readout[i // n] = v - (alpha / m) * (edge[i + 1] - edge[i - 1]) / (2 * h)
    return readout, drive


def march(wave, steps, source, rows=None, readout=None):
    """Drive the Yee line with a compact modulated pulse in each incident channel.

    The outgoing left wave cannot reach the artificial boundary during
    the record. For the uniform reference the same applies on the right.
    """
    t, iq = wave.t, 1j * wave.q
    start = 0 if rows is not None else steps
    count = start + source + steps + 2
    profile = np.ones((count, 4))
    if rows is not None:
        profile[: len(rows)] = rows
    c, m, r, b = profile.T
    e = np.zeros((count, 2, 2), complex)
    v = np.zeros_like(e)
    ex = np.zeros((count, 2), complex)
    hx = np.zeros_like(ex)
    fields = np.empty((steps, source - 1, 4, 2), complex)
    kicks = np.zeros((steps, 2, 2), complex)
    pulse = np.arange(steps) / (0.60 * steps)
    pulse = np.sin(np.pi * np.minimum(pulse, 1)) ** 8 * np.exp(-1j * wave.w * t * np.arange(steps))
    probes = slice(start + 1, start + source)
    for i, incident in enumerate(pulse):
        e[start + source] += np.eye(2) * incident
        fields[i, :, :2] = e[probes]
        # H at (i+1/2)T, E at iT.
        v[1:-1] += (t / m[1:-1, None, None]) * (e[2:] - e[1:-1])
        v[1:-1, 0] += iq * (t / m[1:-1, None]) * ex[1:-1]
        hx -= iq * (t * r[:, None]) * e[:, 1]
        if rows is not None:
            f = e[1].copy()
            f[0] += iq * ex[0]
            kicks[i] = (t / 2) * f
            v[0] = np.einsum("ijk,ikl->jl", readout[: i + 1], kicks[: i + 1][::-1])
        fields[i, :, 2:] = v[start : start + source - 1]
        e[1:] += (t / c[1:, None, None]) * (v[1:] - v[:-1])
        e[:, 1] -= iq * (t / c[:, None]) * hx
        ex += iq * (t * b[:, None]) * v[:, 0]
        if rows is not None:
            kicks[i] += (t / 2) * e[1]
            kicks[i, 0] += (t / 2) * iq * ex[0]
    return fields, kicks


def extract(wave, fields, planes):
    """Recover the electric and magnetic traveling waves directly at x=0."""
    planes = np.asarray(planes)
    temporal = np.exp(1j * wave.w * wave.t * np.arange(len(fields)))
    values = np.einsum("i,ijkl->jkl", temporal, fields[:, planes - 1])
    values[:, 2:] *= np.exp(0.5j * wave.w * wave.t)
    phase = np.array([-1j, 1j]) * wave.x
    basis_e = np.kron(np.exp(planes[:, None] * phase), np.eye(2))
    basis_h = np.kron(np.exp((planes[:, None] - 0.5) * phase) * [1, -1], np.diag(wave.admittance))
    basis = np.vstack([basis_e, basis_h])
    samples = np.vstack([values[:, :2].reshape(-1, 2), values[:, 2:].reshape(-1, 2)])
    fit, _, rank, s = np.linalg.lstsq(basis, samples, rcond=None)
    if rank != 4 or np.linalg.norm(fit[:2]) < 1e-8:
        raise ArithmeticError("Transient fit has no incident field or unresolved waves")
    error = np.linalg.norm(basis @ fit - samples) / np.linalg.norm(samples)
    scale = np.sqrt(wave.admittance)
    reflection = scale[:, None] * (fit[2:] @ np.linalg.inv(fit[:2])) / scale[None, :]
    return reflection, fit[:2], error, s[0] / s[-1]


def harmonics(wave, kicks, drive, incident):
    """Fold the measured transient drive relative to the slow exchange midpoint."""
    n = len(drive) // len(kicks)
    response = drive.reshape(len(kicks), n, 2, 2)
    trace = np.zeros_like(response)
    for j in range(2):
        trace += fftconvolve(response[:, :, :, j, None], kicks[:, None, None, j, :], axes=0)[
            : len(kicks)
        ]
    phase = np.exp(1j * wave.w * wave.t * (0.5 + np.arange(len(drive)) / n))
    envelope = np.einsum("ij,ijab->jab", phase.reshape(len(kicks), n), trace)
    spectrum = np.fft.ifft(envelope, axis=0) @ np.linalg.inv(incident)
    return spectrum, trace


def compute(root, case, depth, steps, gpu=None, sectors=None):
    """Persist each transverse Fourier sector of the unit trace impulse."""
    wave = Wave(case)
    clocks = {values[0] for _, _, _, values in variants(wave)}
    if len(clocks) != 1:
        raise ValueError("Recompute a new strip for every distinct fine step")
    n = next(iter(clocks))
    h = wave.t / n
    if depth < 2 or steps < 1:
        raise ValueError("Expected at least two fine cubes and one host step")
    root.mkdir(parents=True, exist_ok=False)
    xp = np
    if gpu is not None:
        import cupy

        xp = cupy
        cupy.cuda.Device(gpu).use()
    jobs = {}
    for m, l in product(range(wave.r), repeat=2):
        phase, sample = projection(wave, m, l)
        name = f"d{depth}-m{m}-l{l}"
        if np.linalg.norm(sample) >= 1e-13 and (not sectors or name in sectors):
            jobs[name] = dict(
                m=m, l=l, phase=phase.tolist(), projection_norm=np.linalg.norm(sample)
            )
    if not jobs or (sectors and set(sectors) != set(jobs)):
        raise ValueError("No such illuminated Fourier sector")
    path = root / "manifest.json"
    record = dict(
        argv=sys.argv,
        pid=os.getpid(),
        case=case,
        status="running",
        n=n,
        h=h,
        steps=steps,
        depth=depth,
        jobs=jobs,
        completed={},
        failed={},
        source=digest(Path(__file__)),
        start=time.time(),
        device=os.getenv("CUDA_VISIBLE_DEVICES"),
        backend=xp.__name__,
        version=xp.__version__,
    )
    write_json(path, record)
    for key, job in jobs.items():
        start = time.monotonic()
        print(key, "started", flush=True)

        def checkpoint(i, sample):
            block = sample if xp is np else xp.asnumpy(sample)
            if not np.isfinite(block).all():
                raise ArithmeticError(f"Nonfinite DG response at fine step {i}")
            job.update(fine_step=i, elapsed_s=time.monotonic() - start, norm=np.linalg.norm(block))
            print(key, i, "of", steps * n, "elapsed", round(job["elapsed_s"], 2), flush=True)
            write_json(path, record)

        try:
            chain = stack(wave, *projection(wave, job["m"], job["l"]))
            response = impulse(chain, h, depth, steps * n, xp, checkpoint)
            if not np.isfinite(response).all():
                raise ArithmeticError("A nonfinite field occurred in the DG chain")
            file = root / f"{key}.npy"
            np.save(file, response)
            record["completed"][key] = dict(
                sha256=digest(file), shape=response.shape, seconds=time.monotonic() - start
            )
            write_json(path, record)
        except Exception as exc:
            record["failed"][key] = repr(exc)
            record.update(status="failed", end=time.time())
            write_json(path, record)
            raise
    record.update(status="complete", end=time.time())
    write_json(path, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--id", default="Y005")
    parser.add_argument("--depth", type=int, required=True, help="Cubes along the inward DG normal")
    parser.add_argument("--steps", type=int, required=True, help="Host steps")
    parser.add_argument("--sectors", nargs="+", help="Optional subset for a checkpoint restart")
    parser.add_argument("--gpu", type=int, help="Optional device for CuPy matrix products")
    args = parser.parse_args()
    plan = {row["case_id"]: row for row in cases()}
    compute(args.output, plan[args.id], args.depth, args.steps, args.gpu, args.sectors)


if __name__ == "__main__":
    main()
