"""Bound far-end contamination of the fine-clock magnetic impulse.

Work in the periodic interior, on two circles in the spatial Fourier plane.
Use finite trigonometric interpolation with a tail estimate on the inner
circle. Compare against the screened *impulse*, before pulse convolution.
All matrix norms and maxima are evaluated in double precision.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .sweep import cases, digest
from .transient import Wave, variants, projection, stack

# Circle shift, number of angular samples, dyadic powers through 2**level.
OUTER = (0.90, 320, 7)
INNER = (0.40, 512, 11)
RECORDS = {"Y005": (2048, 512), "Y219": (3072, 1536)}


def design():
    for name in RECORDS:
        wave = Wave(cases()[int(name[1:]) - 1])
        for m, l in product(range(wave.r), repeat=2):
            if name == "Y219" and m > l:
                continue
            if np.linalg.norm(projection(wave, m, l)[1]) >= 1e-13:
                yield name, m, l


def operators(name, m, l):
    wave = Wave(cases()[int(name[1:]) - 1])
    (n,) = {v[0] for _, _, _, v in variants(wave)}
    h = wave.t / n
    local, side, face, drive = stack(wave, *projection(wave, m, l))
    base = h * local
    offset = np.zeros_like(base)
    rows, cols = side.shape
    if rows + cols > len(base):
        raise ArithmeticError("Overlapping left and right trace blocks")
    offset[-rows:, :cols] = h * side
    np.testing.assert_allclose(base, base.conj().T, rtol=0, atol=2e-14)
    if not np.isfinite(base).all():
        raise ArithmeticError("Invalid bulk stencil")
    params = dict(
        clock=n,
        h=h,
        local_norm=np.linalg.norm(base, 2),
        offset_norm=np.linalg.norm(h * side, 2),
        face_norm=np.linalg.norm(h * face, 2),
        drive_norm=np.linalg.norm(drive, 2),
    )
    return base, offset, params


def powers(b, level):
    """For B the scaled bulk curl, A^m has blocks C ± B P/2, −P and P."""
    identity = np.eye(len(b))
    c = identity - 0.5 * (b @ b)
    p = b
    for j in range(level + 1):
        yield c, p
        if j < level:
            p = 2 * (p @ c)
            c = 2 * (c @ c) - identity


def sample(base, offset, params, theta, shift, level):
    z = np.exp(shift + 1j * theta)
    b = base + z * offset + offset.conj().T / z
    # The forward and backward maps have disjoint input and output spaces.
    upper = params["local_norm"] + np.exp(abs(shift)) * params["offset_norm"]
    return np.array(
        [
            np.sqrt(2 * (np.linalg.norm(c) ** 2 + (1 + (upper / 2) ** 2) * np.linalg.norm(p) ** 2))
            for c, p in powers(b, level)
        ]
    )


def collect(job):
    path, name, m, l = job
    base, offset, params = operators(name, m, l)
    values = dict(**params, source=digest(Path(__file__)))
    key = f"{name}-{m}{l}"
    print(key, "started", flush=True)
    for field, (shift, size, level) in (("outer", OUTER), ("inner", INNER)):
        data = np.empty((size, level + 1))
        for j in range(size):
            data[j] = sample(base, offset, params, 2 * np.pi * j / size, shift, level)
            if not np.isfinite(data[j]).all() or np.any(data[j] < 1):
                raise ArithmeticError(f"Invalid circle sample {key} {field} {j}")
            if (j + 1) % 64 == 0:
                print(
                    key,
                    field,
                    j + 1,
                    "of",
                    size,
                    "log norm",
                    np.log(data[: j + 1, -1]).max(),
                    flush=True,
                )
        values[field] = data
    np.savez_compressed(path / f"{key}.npz", **values)
    print(key, "complete", flush=True)


def interpolation(size, degree):
    """Bound a degree-d Laurent polynomial by its values at equally spaced angles.

    The interpolation kernel is a phased product of two geometric sums,
    of lengths M and M-2d. Divide by M-2d. Its Fourier coefficients are one
    through degree d, zero at every aliased copy. Discrete Cauchy–Schwarz
    on the kernel gives the stated factor, also for matrix-valued samples.
    """
    if not 0 <= degree < size / 2:
        raise ValueError("Insufficient angular samples")
    return np.sqrt(size / (size - 2 * degree))


def envelope(outer, inner, kappa):
    """For each dyadic power bound both angular maxima, including unsampled angles."""
    wide, _, high = OUTER
    shift, size, level = INNER

    def checked(data, plan):
        if data.shape != (plan[1], plan[2] + 1) or not np.isfinite(data).all() or data.min() < 1:
            raise ValueError("Incomplete trigonometric samples")
        # Small allowance on the evaluated norms, not interval arithmetic.
        return data.max(axis=0) * 1.00001

    a, b = checked(outer, OUTER), checked(inner, INNER)
    outer_block = interpolation(len(outer), 2**high) * a[high]
    rows = []
    for j in range(level + 1):
        m = 2**j
        big = interpolation(len(outer), m) * a[j] if j <= high else outer_block ** (m // (2**high))
        # After shifting by +sigma or -sigma the singular values agree.
        # Bound both tails on the smaller circle with the larger circle.
        candidates = []
        for d in range(min(size // 2, m + 1)):
            tail = (
                0
                if d == m
                else 2 * big * np.exp(-(wide - shift) * (d + 1)) / (-np.expm1(shift - wide))
            )
            bound = interpolation(size, d) * (b[j] + tail) + tail
            candidates.append((bound, d, tail))
        estimate, degree, tail = min(candidates)
        # A polynomial of degree m has at most exp(m*sigma) times
        # its unshifted maximum, by the maximum modulus principle.
        upper = min(estimate, kappa * np.exp(shift * m) if m <= 64 else np.inf)
        rows.append(
            dict(m=m, outer_bound=big, inner_sample=b[j], degree=degree, tail=tail, bound=upper)
        )
    return pd.DataFrame(rows)


def echo_estimate(params, outer, inner, depth, count):
    """Compare finite and half-line unit impulses by cutting the uniform chain twice."""
    # Any cut drops a link. The driven end adds just one face block.
    beta = params["local_norm"] + params["offset_norm"] + params["face_norm"]
    if not 0 < beta < 2:
        raise ArithmeticError("Missing lossless Verlet norm bound")
    kappa = np.sqrt((1 + beta / 2) / (1 - beta / 2))
    table = envelope(outer, inner, kappa)
    logs = np.log(table.bound.to_numpy())
    times = table.m.to_numpy()
    shift = INNER[0]
    estimates = []
    for j, m in enumerate(times):
        gamma = logs[j] / m
        # All times are a multiple of m plus binary remainder terms.
        prefix = np.maximum(0, logs[:j] - gamma * times[:j]).sum()
        # Three possible end insertions, one crossing in each direction,
        # then sum over the time of the far cut. Norm of a cut <= 2*kappa.
        insert = np.log1p(2 * kappa**2 / np.expm1(gamma))
        log_bound = (
            np.log(params["h"] * params["drive_norm"] ** 2 * count * 2 * kappa)
            + 2 * (prefix - shift * (depth - 3))
            + 3 * insert
            + count * gamma
        )
        estimates.append((log_bound, m, gamma, prefix))
    log_bound, block, gamma, prefix = min(estimates)
    return dict(
        **params,
        depth=depth,
        fine_steps=count,
        beta=beta,
        kappa=kappa,
        block=block,
        growth=gamma,
        log_prefactor=prefix,
        log10_impulse_bound=log_bound / np.log(10),
    ), table


def report(paths, dest):
    summary, blocks = [], []
    expected = set(design())
    for path in paths:
        for raw in sorted(path.glob("*.npz")):
            name, sector = raw.stem.split("-")
            m, l = map(int, sector)
            expected.remove((name, m, l))
            base, offset, params = operators(name, m, l)
            depth, steps = RECORDS[name]
            with np.load(raw, allow_pickle=False) as data:
                if data["source"].item() != digest(Path(__file__)):
                    raise ValueError("Changed impulse bound source")
                for key, value in params.items():
                    np.testing.assert_allclose(value, data[key], rtol=2e-13)
                for key, (angle, num, level) in (("inner", INNER), ("outer", OUTER)):
                    curve = data[key]
                    i = np.argmax(curve[:, -1])
                    repeated = sample(base, offset, params, 2 * np.pi * i / num, angle, level)
                    np.testing.assert_allclose(repeated, curve[i], atol=0, rtol=1e-8)
                row, table = echo_estimate(
                    params, data["outer"], data["inner"], depth, steps * params["clock"]
                )
            tag = dict(case_id=name, sector_m=m, sector_l=l)
            summary.append(
                dict(
                    **tag,
                    **row,
                    sha256=digest(raw),
                    multiplicity=1 + int(name == "Y219" and m != l),
                )
            )
            blocks.append(table.assign(**tag))
    if expected:
        raise ValueError(f"Missing sectors {expected}")
    frame = pd.DataFrame(summary)
    values = pd.concat(blocks, ignore_index=True)
    if any(not np.isfinite(df.select_dtypes("number")).all().all() for df in (frame, values)):
        raise ArithmeticError("Nonfinite impulse estimate")
    dest.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dest / "pulse_termination.csv", index=False)
    values.to_csv(dest / "pulse_termination_blocks.csv", index=False)
    print(frame.groupby("case_id").log10_impulse_bound.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--report", nargs="+", type=Path)
    parser.add_argument("--only", nargs="+", help="Sector IDs e.g. Y005-00")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.report:
        report(args.report, args.path)
    else:
        selected = {f"{name}-{m}{l}": (args.path, name, m, l) for name, m, l in design()}
        jobs = [selected[k] for k in (args.only or selected)]
        if not jobs or len(set(jobs)) != len(jobs):
            parser.error("Need unique sectors")
        args.path.mkdir(parents=True, exist_ok=False)
        if args.workers == 1:
            for job in jobs:
                collect(job)
        else:
            with ProcessPoolExecutor(args.workers) as pool:
                list(pool.map(collect, jobs))
