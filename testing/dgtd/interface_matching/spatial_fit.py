"""Fit passive three-row storage with the ordinary exchange law on frozen DG maps."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from gprMax.dgtd.matching import REFERENCE, SPATIAL, WHITNEY
from . import modal, strip, sweep, transmission

DATA = modal.REPO / "runs/dgtd_interface_validation"
FITS = modal.FROZEN / "joint.json"


def production_cases():
    """Use the full cubic Yee CFL step, T = 1/sqrt(3), throughout."""
    return [c for c in sweep.cases() if float(c["host_courant_factor"]) == 1.0]


def training(case):
    """Train on the two original full-Courant resolutions and azimuths."""
    if case["series"] not in ("pilot", "angle") or float(case["host_cpw"]) == 8:
        return False
    angle, phi = float(case["theta_deg"]), float(case["phi_deg"])
    return angle <= 70 and (
        (phi == 0 and angle % 10 == 0) or (phi == 45 and angle in (30, 45, 55, 60, 65, 70))
    )


def projections(path):
    """Build exact incident-frequency field and flux maps, independently of the fit."""
    fields = {}
    for case in production_cases():
        wave = modal.Wave(case)
        n, _, _ = modal.clock(wave, WHITNEY, 1)
        e, f, _ = transmission.principal(wave, n)
        fields[case["case_id"]] = np.stack([e, f])
    np.savez_compressed(path, **fields)


class Sample:
    """Polarized fields and modal power at the production Yee clock."""

    def __init__(self, case, maps, fields):
        if float(case["host_courant_factor"]) != 1:
            raise ValueError("The spatial study requires full host Courant")
        self.case = case
        self.key = key = case["case_id"]
        self.wave = wave = modal.Wave(case)
        self.n, _, _ = modal.clock(wave, WHITNEY, 1)
        self.g = maps[f"{key}/G_{self.n}"]
        self.lift = maps[f"{key}/L_{self.n}"]
        self.electric, self.flux = fields[key]
        self.scale = (
            np.cos(wave.w * wave.t / (2 * self.n)) / np.cos(wave.w * wave.t / 2) / wave.target
        )
        self.ref = self.evaluate(WHITNEY)

    def evaluate(self, rows, scale=1.0, check=False):
        wave = self.wave
        n, alpha, _ = modal.clock(wave, rows, scale)
        if n != self.n:
            raise ValueError(f"New radiation map required at {self.key} n={n}")
        r, f = modal.response(wave, rows, alpha, self.g, self.lift)
        p = modal.power(wave, self.g, f)
        main = np.sum((f[0].conj() * (self.flux @ f[0])).real, axis=0) * self.scale
        angle = np.angle(np.diag(self.electric @ f[0]))
        reflected = np.sum(abs(r) ** 2, axis=0)
        if check:
            if np.max(abs(1 - reflected - p.sum(axis=0))) > 1e-5 or p.min() < -2e-7:
                raise ArithmeticError(f"Invalid power balance {self.key}")
            port, samples = strip.fine_period(wave, rows, alpha, self.g, self.lift)
            sr, sf, _, _ = strip.measure(wave, rows, port, samples)
            np.testing.assert_allclose(sr, r, rtol=0, atol=1e-8)
            np.testing.assert_allclose(sf, f, rtol=0, atol=1e-8)
        return np.array([reflected, main, p[1:].sum(axis=0), angle])


def samples(path):
    hashes = json.loads((DATA / "checksums.json").read_text())["artifacts"]
    for name in ("planar_spectra.npz", "planar.csv.gz"):
        if sweep.digest(DATA / name) != hashes[name]:
            raise ValueError(f"Changed archived data {name}")
    with (
        np.load(DATA / "planar_spectra.npz", allow_pickle=False) as maps,
        np.load(path, allow_pickle=False) as fields,
    ):
        data = [Sample(c, maps, fields) for c in production_cases()]
    df = pd.read_csv(DATA / "planar.csv.gz")
    base = df[(df.calculation == "half-space") & (df.model == "Whitney")].set_index(
        ["case_id", "pol"]
    )
    for s in data:
        for i, pol in enumerate(("TM", "TE")):
            row = base.loc[(s.key, pol)]
            np.testing.assert_allclose(
                s.ref[:3, i], [row.power, row.P_main, row.P_other], atol=2e-12, rtol=2e-10
            )
    return data


def old_fit():
    return np.array(json.loads(FITS.read_text())["current_diagonal"]["coeff"]).reshape(3, 4)


def unpack(x):
    """Preserve the M, R and B sums, allow a fitted electric storage excess."""
    change = x[:8].reshape(2, 4)
    rows = WHITNEY + np.vstack([change, -change.sum(axis=0)])
    rows[0, 0] += x[8]
    return rows


def pack(rows):
    delta = rows - WHITNEY
    excess = delta[:, 0].sum()
    delta[0, 0] -= excess
    return np.r_[delta[:2].ravel(), excess]


def margins(rows):
    """Schur complements of the two slow Yee blocks at the band edge (shell.py)."""
    c, m, r, b = np.vstack([rows, np.ones(4)]).T
    h = 12 * m - 8 * b - np.r_[1 / c[1:], 1] - np.r_[0, 1 / c[1:]]
    e = 12 * c[1:] - 8 * r[1:] - 1 / m[1:] - 1 / m[:-1]

    def minimum(d, edge):
        d[-1] -= 1
        matrix = np.diag(d) + np.diag(edge, 1) + np.diag(edge, -1)
        return np.linalg.eigvalsh(matrix)[0]

    return np.array([minimum(h, 1 / c[1:]), minimum(e, 1 / m[1:-1])])


def fit(data, start, budget=120, *, penalties=(0.00025, 0.001, 0.15)):
    train = [s for s in data if training(s.case)]
    baseline = np.stack([s.ref for s in train])
    if len(train) != 28:
        raise ValueError("Incomplete fit design")

    def residual(x):
        rows = unpack(x)
        if rows.min() < 0.06:
            return np.full(10 * len(train) + 11, 100 * (1 - rows.min()))
        values = np.stack([s.evaluate(rows) for s in train])
        power, main, other, phase = values.transpose(1, 0, 2)
        ref, p0, harmonics, _ = baseline.transpose(1, 0, 2)
        # A floor in *power* avoids chasing a null at the expense of oblique cases.
        relative = np.sqrt(power / (ref + 1e-6))
        return np.r_[
            relative.ravel(),
            5 * np.maximum(relative - 0.9, 0).ravel(),
            np.maximum(p0 - main, 0).ravel() / penalties[0],
            np.maximum(other - harmonics, 0).ravel() / penalties[1],
            phase.ravel() / penalties[2],
            100 * np.minimum(margins(rows) - 0.025, 0),
            x,
        ]

    result = least_squares(
        residual,
        pack(start),
        bounds=(np.r_[[-0.42] * 8, -0.04], np.r_[[0.42] * 8, 0.15]),
        max_nfev=budget,
        ftol=1e-7,
        xtol=1e-7,
    )
    rows = unpack(result.x)
    if rows.min() < 0.06 or margins(rows).min() <= 0:
        raise ArithmeticError("Rejected nonpositive mass or slow stability margin")
    return dict(
        penalties=list(penalties),
        rows=rows.tolist(),
        margins=margins(rows).tolist(),
        evaluations=result.nfev,
        cost=result.cost,
        converged=result.success,
        training=[s.key for s in train],
    )


def compare(data, fitted, dest):
    """Recompute the controls on exactly the same clocks. Check the new fit with the strip."""
    arms = {
        "whitney": (WHITNEY, 1),
        "fixed_a": (REFERENCE, 1),
        "fixed_b": (old_fit(), 1),
        "combined": (REFERENCE, 1 / 16),
        "candidate": (fitted, 1),
    }
    records = []
    for sample in data:
        case = sample.case
        for name, (profile, scale) in arms.items():
            response = sample.evaluate(profile, scale, check=name == "candidate")
            _, alpha, bound = modal.clock(sample.wave, profile, scale)
            for j, pol in enumerate(("TM", "TE")):
                power, main, other, phase = response[:, j]
                group = case["series"]
                if group in ("pilot", "angle"):
                    group = "full"
                if group == "grazing" and not sample.flux.any():
                    group = "cutoff"
                records.append(
                    dict(
                        **case,
                        group=group,
                        full_fit_sample=training(case),
                        model=name,
                        pol=pol,
                        pooled=float(case["theta_deg"]) != 0 or pol == "TE",
                        n=sample.n,
                        alpha=alpha,
                        bound=bound,
                        scale=scale,
                        reflection_dB=10 * np.log10(power),
                        gain_dB=10 * np.log10(sample.ref[0, j] / power),
                        P_main=main,
                        gain_pp=100 * (main - sample.ref[1, j]),
                        P_other=other,
                        phase_deg=np.rad2deg(phase) if sample.flux.any() else None,
                    )
                )
    result = pd.DataFrame(records)
    if not np.isfinite(result.drop(columns="phase_deg").select_dtypes("number")).all().all():
        raise ValueError("Nonfinite measurements")
    result.to_csv(dest / "planar.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    def wins(x):
        return int((x > 0).sum())

    summary = (
        result[result.pooled]
        .groupby(["group", "model"])
        .agg(
            count=("gain_dB", "size"),
            reflection_wins=("gain_dB", wins),
            median_gain_dB=("gain_dB", "median"),
            worst_gain_dB=("gain_dB", "min"),
            transmission_wins=("gain_pp", wins),
            median_gain_pp=("gain_pp", "median"),
            worst_gain_pp=("gain_pp", "min"),
            median_other=("P_other", "median"),
            max_other=("P_other", "max"),
            max_abs_phase_deg=("phase_deg", lambda x: x.abs().max()),
        )
    )
    summary.to_csv(dest / "summary.csv")
    print(summary.round(4).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Regenerate field maps and coefficients in a new directory",
    )
    args = parser.parse_args()
    dest = args.dest
    path = dest / "projections.npz"
    if args.refit:
        dest.mkdir(parents=True, exist_ok=False)
        projections(path)
    data = samples(path)
    if args.refit:
        sweep.write_json(dest / "fit.json", fit(data, old_fit()))
    result = json.loads((dest / "fit.json").read_text())
    if [s.key for s in data if training(s.case)] != result["training"]:
        raise ValueError("Different training samples")
    rows = np.array(result["rows"])
    np.testing.assert_allclose(margins(rows), result["margins"], atol=1e-13)
    if not args.refit:
        np.testing.assert_array_equal(rows, SPATIAL)
    compare(data, rows, dest)


if __name__ == "__main__":
    main()
