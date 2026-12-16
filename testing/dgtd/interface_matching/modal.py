"""Fully discrete semi-infinite scattering at the specified host and DG clocks."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from gprMax.dgtd.matching import EXCHANGE_SCALE, REFERENCE, WHITNEY, clock_rows, exchange_weight

REPO = Path(__file__).resolve().parents[3]
FROZEN = REPO / "runs/dgtd_interface_matching"
# The frozen scripts use unqualified imports from the planar study.
sys.path.insert(0, str(REPO / "testing/dgtd/planar_interface"))
try:
    from runs.dgtd_interface_matching import oblique
    from planar import gram
finally:
    sys.path.pop(0)

I = np.eye(2)
TM, TE = np.diag([1.0, 0.0]), np.diag([0.0, 1.0])


class Wave:
    def __init__(self, case, eta=1e-8):
        self.p = int(case["dg_order"])
        self.r = int(case["fine_cubes_per_host"])
        self.t = float(case["host_courant_factor"]) / np.sqrt(3.0)
        self.w = 2 * np.pi / float(case["host_cpw"])
        self.wc = self.w + 1j * eta
        self.omega = 2 * np.sin(self.w * self.t / 2) / self.t
        theta, phi = np.deg2rad([float(case["theta_deg"]), float(case["phi_deg"])])
        u = np.array([np.cos(theta), np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi)])
        k = brentq(
            lambda k: np.sum((2 * np.sin(k * u / 2)) ** 2) - self.omega**2, 0.0, 2.0, xtol=2e-15
        )
        self.x, self.ky, self.kz = k * u
        sy, sz = 2 * np.sin(k * u[1:] / 2)
        self.q = np.hypot(sy, sz)
        self.basis = np.array([[sy, -sz], [sz, sy]]) / self.q if self.q else I
        normal = 2 * np.sin(self.x / 2) / self.omega
        self.admittance = np.array([1 / normal, normal])
        self.target = self.admittance * np.cos(self.x / 2)

    def poles(self, n):
        phi = (self.wc * self.t + 2 * np.pi * np.arange(n)) / n
        mu = 2 * n * np.sin(phi / 2) / self.t
        weight = np.sin(self.wc * self.t) / (2 * n * np.tan(phi / 2))
        return mu, weight, phi


@lru_cache(None)
def _lift(p, r):
    return gram(p, r, 0.0)[1, 1], gram(p, r, np.pi)[1, 1]


def clock(wave, rows, scale):
    c, m, r, _ = rows[0]
    g0, gpi = _lift(wave.p, wave.r)
    bound = (1 / m + max(g0, gpi + 4 * r) + 4 * r) / c
    # Six tetrahedra per unit cube. Use the same insphere diameter and
    # 0.75 DG Courant setting as the frozen uniform Verlet study.
    rate = max((wave.p + 1) ** 2 * (1 + np.sqrt(2)) * wave.r, np.sqrt(bound))
    n = 2 * int(np.ceil(wave.t * rate / (2 * 0.75)))
    return n, scale * exchange_weight(bound, wave.t), bound


def variants(wave, extra=False):
    # The factorial controls reuse exactly the same spatial array at either
    # exchange scale. Only the fifth arm changes the rows with the clock.
    for name, rows, scale in (
        ("Whitney", WHITNEY, 1.0),
        ("Temporal", WHITNEY, EXCHANGE_SCALE),
        ("Spatial", REFERENCE, 1.0),
        ("Combined", REFERENCE, EXCHANGE_SCALE),
    ):
        yield name, rows, scale, clock(wave, rows, scale)
    if not np.isclose(wave.t, 1 / np.sqrt(3)) or (wave.p, wave.r) != (3, 4):
        rows = REFERENCE
        for _ in range(32):
            n, alpha, _ = clock(wave, rows, EXCHANGE_SCALE)
            revised = clock_rows(wave.t, n, alpha)
            if np.max(abs(revised - rows)) < 5e-15:
                break
            rows = revised
        else:
            raise ValueError("Clock correction failed to converge")
        yield "Clock rule", rows, EXCHANGE_SCALE, clock(wave, rows, EXCHANGE_SCALE)
    if extra:
        rows = WHITNEY.copy()
        for _ in range(32):
            n, alpha, _ = clock(wave, rows, 1.0)
            a2 = wave.t**2 / 6 + (wave.t / n) ** 2 / 12 + 2 * alpha
            b2 = 5 * wave.t**2 / 24 + (wave.t / n) ** 2 / 24 + 2 * alpha
            m = 0.5 + np.sqrt(0.125 - b2)
            c = m - 0.5 + a2 / m
            if abs(rows[0, 0] - c) < 5e-15:
                break
            rows[0] = c, m, c, m
        else:
            raise ValueError("One-row control failed to converge")
        yield "One row", rows, 1.0, clock(wave, rows, 1.0)


def response(wave, rows, alpha, radiation, gram_matrix):
    """Condense all fast poles, then propagate the admittance out to row 3."""
    n = len(radiation)
    c, m, r, b = rows[0]
    mu, weights, _ = wave.poles(n)
    lam = mu**2
    om, q2 = wave.omega, wave.q**2
    d = (I / m + r * q2 * TE) / c
    rho = 1 / (c * m)
    poles = np.linalg.inv(lam[:, None, None] * I - d + 1j * mu[:, None, None] * radiation / c)
    s2 = np.sin(wave.wc * wave.t / 2) ** 2
    moment = s2 * (-2 * alpha * I + alpha**2 * (d + gram_matrix / c))
    dynamic = np.einsum("l,lij->ij", weights * (1 - alpha * lam) ** 2, poles)
    port = (I + rho * (moment + dynamic - alpha**2 * (weights @ lam) * I)) / m
    y = 1j / om * np.linalg.solve(I - b * q2 / om**2 * port @ TM, port)
    for ce, mh, rh, be in rows[1:]:
        y -= 1j * (om * ce * I - rh * q2 / om * TE)
        y = y @ np.linalg.inv(I - 1j * (om * mh * I - be * q2 / om * TM) @ y)
    # Solve for field amplitudes at the physical join, before power scaling.
    e = np.exp(-1j * wave.x * len(rows))
    h = np.exp(-1j * wave.x * (len(rows) - 0.5))
    adm = np.diag(wave.admittance)
    refl = np.linalg.solve(adm / h + y / e, adm * h - y * e)
    v = adm @ (h * I - refl / h)
    electric = e * I + refl / e
    for ce, mh, rh, be in rows[:0:-1]:
        electric += 1j * (om * mh * I - be * q2 / om * TM) @ v
        v += 1j * (om * ce * I - rh * q2 / om * TE) @ electric
    forcing = electric - 1j * b * q2 / om * TM @ v
    np.testing.assert_allclose(v, 1j / om * port @ forcing, rtol=1e-10, atol=1e-11)
    spectrum = (
        -rho * np.cos(wave.w * wave.t / 2) * (1 - alpha * lam[:, None, None]) * (poles @ forcing)
    )
    scale = np.sqrt(wave.admittance)
    return scale[:, None] * refl / scale[None, :], spectrum


def power(wave, radiation, spectrum):
    _, _, phi = wave.poles(len(radiation))
    coeff = np.cos(phi.real / 2) / np.cos(wave.w * wave.t / 2)
    return (
        np.sum((spectrum.conj() * (radiation @ spectrum)).real, axis=1)
        * coeff[:, None]
        / wave.target
    )


def bulk_cutoff(wave, n):
    """Identify the physical Bloch pair at zero normal phase by overlap.

    A centered tetrahedral curl can have other branches at the same temporal
    frequency. Select the two physical helicities using a mass-normalized
    sampled transverse plane wave, instead of counting all real DG power.
    """
    from itertools import permutations
    from scipy.linalg import eigh
    from gprMax.dgtd.reference import ReferenceTet

    k = np.array([0.0, wave.ky, wave.kz]) / wave.r
    if np.linalg.norm(k) == 0:
        return 0.0, 1.0, True
    base, cy, cz, trace, j, _, _ = oblique.unit_cell(wave.p)
    left, right = np.split(trace, 2)
    cx = -0.5 * right.T @ j @ left
    curl = base.astype(complex)
    for angle, block in zip(k, (cx, cy, cz)):
        curl += np.exp(1j * angle) * block + np.exp(-1j * angle) * block.T
    eigen, vectors = eigh(curl, driver="evd")
    ref = ReferenceTet(wave.p)
    tet = np.array(
        [
            np.vstack((np.zeros(3), np.eye(3)[list(order)].cumsum(0)))
            for order in permutations(range(3))
        ]
    )
    plane = np.exp(1j * (ref.nodes @ tet) @ k) @ np.linalg.cholesky(ref.mass)
    axis = np.array([1.0, 0.0, 0.0])
    target = np.stack(
        [axis + sign * 1j * np.cross(k / np.linalg.norm(k), axis) for sign in (-1, 1)]
    )
    trial = np.stack([np.kron(plane.ravel(), v) for v in target])
    overlap = abs(trial.conj() @ vectors) ** 2 / np.sum(abs(trial) ** 2, axis=1)[:, None]
    indices = np.argmax(overlap, axis=1)
    cutoff = float(max(abs(eigen[indices])) * wave.r)
    return cutoff, float(overlap.max(1).min()), bool(wave.poles(n)[0][0].real > cutoff)
