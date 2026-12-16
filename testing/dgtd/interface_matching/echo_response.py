"""Propagate a finite-stack termination estimate to the pulse reflection fit.

Use the lossless invariants at the fast and slow clocks. The bound estimates
only the effect of a missing continuation during the same finite observation.
It does not cover roundoff, pulse bandwidth or truncation of the DFT.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .echo_bound import INNER, OUTER, RECORDS, design, echo_estimate, operators, powers
from .modal import Wave, variants
from .sweep import cases, digest
from .transient import extract


def slow_norm(cells, q):
    """Row-sum bound on the unfiltered normalized slow curl of a half-line."""
    if cells.shape != (3, 4) or np.min(cells) <= 0:
        raise ValueError("Need three positive Yee rows")
    c, m, r, b = np.vstack([cells, np.ones((6, 4))]).T
    # Far enough into the uniform tail to include every row stencil of D D*.
    # Columns start at E_1. Append Ex columns (TM) or Hx rows (TE).
    d = np.diff(np.eye(len(c)), axis=0)[:, 1:] / np.sqrt(m[:-1, None] * c[None, 1:])
    tm = np.hstack([d, 1j * q * np.diag(np.sqrt(b[:-1] / m[:-1]))])
    te = np.vstack([d, -1j * q * np.diag(np.sqrt(r[1:] / c[1:]))])
    return np.sqrt(max(np.abs(a @ a.conj().T).sum(axis=1).max() for a in (tm, te)))


def response_bound(wave, rows, n, alpha, steps, beta, drive_sq, impulse):
    """Map the worst perturbation of a two-port impulse to the stacked probe DFT."""
    t, q, h = wave.t, wave.q, wave.t / n
    c, m, r, b = rows[0]
    slow = t * slow_norm(rows, q)
    gamma = (1 / m + q**2 * r + drive_sq) / c
    fast = np.hypot(beta, h * np.sqrt(gamma))
    if not (max(slow, fast) < 2 and 0 <= alpha * gamma <= 1 and impulse > 0):
        raise ArithmeticError("Missing positive Verlet or contractive filter bound")
    count = steps * n
    rho_s, rho_f = 1 - (slow / 2) ** 2, 1 - (fast / 2) ** 2
    # Unit exterior impulse J. The artificial drive at step zero accounts
    # for the application of the filter to the initial magnetic state.
    drive = max(alpha / (m * c * h), 1 / np.sqrt(m * c * rho_f))
    edge = h / (c * np.sqrt(rho_f)) * count * (count + 1) / 2 * impulse * drive
    port = ((count + 0.5) * h + alpha / h) * edge / m
    # At most one unit jump per step on an unmodified exterior edge.
    tangent = np.sqrt(1 / rows[1, 0] + q**2 * b)
    kicks_l1 = steps**2 * t * tangent / np.sqrt(rho_s)
    state = steps * t * tangent * port * kicks_l1
    dft = steps * np.sqrt(2 / rho_s) * state
    return dict(
        fast_upper=fast,
        slow_upper=slow,
        filter_alpha_gamma=alpha * gamma,
        steps=steps,
        n=n,
        impulse_bound=impulse,
        drive_bound=drive,
        edge_error=edge,
        port_error=port,
        kicks_bound=kicks_l1,
        state_error=state,
        dft_error=dft,
    )


def fit_bound(wave, planes, reflection, incident, dft_error):
    """Propagate the stacked staggered DFT error through the actual least squares fit."""
    x = np.asarray(planes)
    if len(x) < 3 or np.min(x) < 4 or len(np.unique(x)) != len(x):
        raise ValueError("Need distinct probes entirely in the uniform region")
    # Orthogonal electric components give independent TM and TE design matrices.
    phase = wave.x * np.array([-1j, 1j])
    electric = np.exp(x[:, None] * phase)
    magnetic = np.exp((x[:, None] - 0.5) * phase) * [1, -1]
    smallest = min(
        np.linalg.svd(np.vstack([electric, y * magnetic]), compute_uv=False)[-1]
        for y in wave.admittance
    )
    fit = dft_error / smallest
    strength = np.linalg.svd(incident, compute_uv=False)[-1]
    if not 0 < fit < strength:
        raise ArithmeticError("Cannot exclude a singular incident-wave fit")
    weight = np.sqrt(wave.admittance)
    unscaled = reflection / weight[:, None] * weight[None, :]
    error = weight.max() / weight.min() * (1 + np.linalg.norm(unscaled, 2)) * fit / (strength - fit)
    return dict(fit_smin=smallest, incident_smin=strength, fit_error=fit, reflection_error=error)


def combined(data, name):
    """Aggregate measured sectors for a two-port error in operator norm."""
    parts = data[data.case_id == name]
    expected = {(m, l) for case, m, l in design() if name == case}
    for row in parts.itertuples():
        pair = (row.sector_m, row.sector_l)
        if pair not in expected:
            raise ValueError("Duplicate or unexpected impulse sector")
        expected.remove(pair)
        if row.multiplicity != 1 + int(name == "Y219" and pair[0] != pair[1]):
            raise ValueError("Missing mirror in norm estimate")
    if expected or not len(parts):
        raise ValueError("Missing impulse sectors")
    # Retain the maximum over time on each sector before the triangle inequality.
    from scipy.special import logsumexp

    impulse = np.exp(
        logsumexp(
            np.log(10.0) * parts.log10_impulse_bound.to_numpy(), b=parts.multiplicity.to_numpy()
        )
    )
    drive_sq = (parts.multiplicity * parts.drive_norm**2).sum()
    return parts.beta.max(), drive_sq, impulse


def bounds(name, folder, data):
    case = next(c for c in cases() if c["case_id"] == name)
    wave = Wave(case)
    depth, length = RECORDS[name]
    inputs = combined(data, name)
    terms = data[data.case_id == name]
    manifest = json.loads((folder / "manifest.json").read_text())
    file = folder / "fields.npz"
    if manifest["file_sha256"] != digest(file):
        raise ValueError("Changed pulse traces")
    with np.load(file, allow_pickle=False) as raw:
        for model, rows, _, (n, alpha, _) in variants(wave):
            if not (
                (terms.depth == depth) & (terms.clock == n) & (terms.fine_steps == n * length)
            ).all():
                raise ValueError("Wrong record length or fine clock in termination estimate")
            for steps in (length // 2, length):
                estimate = response_bound(wave, rows, n, alpha, steps, *inputs)
                for s in manifest["sources"]:
                    if s <= 14:
                        raise ValueError("Pulse source inside probe region")
                    key = f"d{depth}_t{steps}_s{s}_{model}"
                    fields = raw[key + "_fields"]
                    kicks = raw[key + "_kicks"]
                    if fields.shape != (steps, s - 1, 4, 2) or kicks.shape != (steps, 2, 2):
                        raise ValueError("Unexpected trace shape")
                    norm = np.linalg.norm(kicks, ord=2, axis=(1, 2)).sum()
                    if not norm <= estimate["kicks_bound"]:
                        raise ArithmeticError("Lossless pulse estimate violated")
                    end = int(np.ceil(0.60 * steps))
                    for cut, start in ((steps, 4), (steps, 10), (end + (steps - end) // 2, 4)):
                        planes = range(start, start + 5)
                        reflection, incident, *_ = extract(wave, fields[:cut], planes)
                        if (cut, start) == (steps, 4):
                            np.testing.assert_allclose(
                                reflection, raw[key + "_R"], atol=1e-13, rtol=0
                            )
                            np.testing.assert_allclose(
                                incident, raw[key + "_incident"], rtol=1e-12, atol=1e-12
                            )
                        fit = fit_bound(wave, planes, reflection, incident, estimate["dft_error"])
                        yield dict(
                            case_id=name,
                            depth=depth,
                            source=s,
                            model=model,
                            fit_length=cut,
                            first_plane=start,
                            measured_kicks=norm,
                            **estimate,
                            **fit,
                        )


def audit(path):
    """Directly square the full state at each peak and the adjoining midpoint."""
    name, sector = path.stem.split("-")
    m, l = map(int, sector)
    base, side, params = operators(name, m, l)
    unit = np.eye(len(base))
    depth, steps = RECORDS[name]
    with np.load(path) as data:
        _, table = echo_estimate(
            params, data["outer"], data["inner"], depth, steps * params["clock"]
        )
        for key, plan in (("inner", INNER), ("outer", OUTER)):
            shift, num, level = plan
            measured = data[key]
            peak = int(measured[:, -1].argmax())
            for delta in (0, 0.5):
                theta = 2 * np.pi * (peak + delta) / num
                z = np.exp(shift + 1j * theta)
                B = base + side * z + side.conj().T / z
                direct = np.block([[unit, -B], [B, unit - B @ B]])
                eps, ratio = 0.0, 0.0
                for j, (C, P) in enumerate(powers(B, level)):
                    if j:
                        direct = direct @ direct
                    Q = B @ P / 2
                    test = np.block([[C + Q, -P], [P, C - Q]])
                    norm = np.linalg.norm(direct)
                    eps = max(eps, np.linalg.norm(direct - test) / norm)
                    if delta == 0:
                        ratio = max(ratio, norm / measured[peak, j])
                limit = table["bound" if key == "inner" else "outer_bound"].iloc[level]
                bound = norm / limit
                if not (eps < 1e-6 and ratio < 1 + 1e-6 and bound < 1 + 1e-6):
                    raise ArithmeticError(
                        f"Independent check {path.stem} {key} {eps=} {ratio=} {bound=}"
                    )
                yield dict(
                    sector=path.stem,
                    circle=key,
                    grid_index=peak,
                    offset=delta,
                    theta=theta,
                    max_relative_error=eps,
                    final_frobenius=norm,
                    final_limit=limit,
                    max_observed_ratio=ratio if delta == 0 else np.nan,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--traces", nargs=2, type=Path, metavar=("Y005", "Y219"))
    group.add_argument(
        "--audit", nargs="+", type=Path, help="Check full block powers in the given sector folders"
    )
    args = parser.parse_args()
    data = pd.read_csv(args.dest / "pulse_termination.csv")
    if args.audit:
        available = {f"{x.case_id}-{x.sector_m}{x.sector_l}": x.sha256 for x in data.itertuples()}
        files = sorted(p for d in args.audit for p in d.glob("*.npz"))
        expected = {f"{c}-{m}{l}" for c, m, l in design()}
        if sorted(p.stem for p in files) != sorted(expected):
            raise ValueError("Need every sector exactly once")
        results = []
        for path in files:
            if digest(path) != available[path.stem]:
                raise ValueError("Changed circle samples")
            results.extend(audit(path))
            print(path.stem, "verified", flush=True)
        checked = pd.DataFrame(results)
        checked.to_csv(args.dest / "pulse_termination_audit.csv", index=False)
        print(checked.max_relative_error.max())
    else:
        frame = pd.DataFrame(
            row
            for case, path in zip(RECORDS, args.traces, strict=True)
            for row in bounds(case, path, data)
        )
        if not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ArithmeticError("Nonfinite termination result")
        frame.to_csv(args.dest / "pulse_termination_fit.csv", index=False)
        print(frame.groupby("case_id")[["impulse_bound", "port_error", "reflection_error"]].max())


if __name__ == "__main__":
    main()
