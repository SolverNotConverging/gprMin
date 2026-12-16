"""Estimate the fastest numerical branches carried by a transient DG stack."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from . import modal
from .bloch_check import projection
from .sweep import cases


def speeds(job):
    """Differentiate the Hermitian periodic curl and then the Verlet dispersion.

    The eigenvalues have units of inverse fine-cube length. With both
    frequency and normal wave number scaled by r, these factors cancel
    in the velocity. A sampled maximum is a diagnostic, not a bound.
    """
    case, pair, points = job
    wave = modal.Wave(case)
    (n,) = {v[0] for _, _, _, v in modal.variants(wave)}
    h = wave.t / n
    phase, _ = projection(wave, *pair)
    base, cy, cz, trace, j, *_ = modal.oblique.unit_cell(wave.p)
    left, right = np.split(trace, 2)
    cx = -0.5 * right.T @ j @ left
    cell = base.astype(complex)
    for angle, block in zip(phase, (cy, cz)):
        cell += np.exp(1j * angle) * block + np.exp(-1j * angle) * block.T
    peaks = []
    for theta in 2 * np.pi * ((np.arange(points) + 0.5) / points - 0.5):
        coupling = np.exp(1j * theta) * cx
        lam, vectors = eigh(cell + coupling + coupling.conj().T, driver="evd", check_finite=False)
        derivative = 1j * (coupling - coupling.conj().T)
        slope = np.einsum("ij,ij->j", vectors.conj(), derivative @ vectors).real
        speed = slope / np.sqrt(1 - (wave.r * h * lam / 2) ** 2)
        if not np.isfinite(speed).all():
            raise ArithmeticError("Nonpropagating time update")
        index = abs(speed).argmax()
        peaks.append((abs(speed[index]), theta, lam[index]))
    peak, theta, lam = max(peaks)
    return dict(
        case_id=case["case_id"],
        m=pair[0],
        l=pair[1],
        n=n,
        points=points,
        max_speed_over_c=peak,
        normal_phase=theta,
        eigenvalue=lam,
        steps_per_cube_round_trip=2 / (wave.r * wave.t * peak),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--points", type=int, default=128)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    jobs = []
    for i in (5, 219):
        case = cases()[i - 1]
        w = modal.Wave(case)
        for pair in product(range(w.r), repeat=2):
            if np.linalg.norm(projection(w, *pair)[1]) >= 1e-13:
                jobs.append((case, pair, args.points))
    with ProcessPoolExecutor(args.workers) as workers:
        rows = []
        for row in workers.map(speeds, jobs):
            rows.append(row)
            print(row, flush=True)
    args.dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.dest / "pulse_velocities.csv", index=False)


if __name__ == "__main__":
    main()
