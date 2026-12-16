"""Material fits in local wave units with full global timestep."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from gprMax.dgtd.matching import SPATIAL, WHITNEY

from . import dielectric_maps, modal, spatial_fit, sweep
from .spatial_fit import pack, unpack


class Sample(spatial_fit.Sample):
    def __init__(self, root, c):
        if c["global_factor"] != 1 or c["host_courant_factor"] != 1 / np.sqrt(c["er"]):
            raise ValueError("Stage D requires full global Courant and homogeneous local units")
        self.root = root
        self.case = c
        self.key = c["case_id"]
        self.wave = modal.Wave(c)
        self.n = None
        self.ref = self.evaluate(WHITNEY)

    def evaluate(self, rows, scale=1.0, check=False):
        w = self.wave
        n = modal.clock(w, rows, scale)[0]
        if self.n != n:
            path, _ = dielectric_maps.generate(self.root, self.case, n)
            with np.load(path) as z:
                self.propagates = bool(z["propagates"])
                self.g, self.lift, self.electric, self.flux = (
                    z[k] for k in ("G", "L", "electric", "flux")
                )
            self.n = n
            self.scale = np.cos(w.w * w.t / (2 * n)) / np.cos(w.w * w.t / 2) / w.target
        return super().evaluate(rows, scale, check)


def margins(rows, t):
    """Schur complements of the two slow Yee blocks at the band edge (shell.py)."""
    if not 0 < t <= 1 / np.sqrt(3):
        raise ValueError("Clock outside the homogeneous Yee band")
    k = 4 / t**2
    # The uniform tail has diagonal K - 8 - 2 and unit off-diagonals.
    # Round only at the double root of the full vacuum clock.
    d = max(2.0, k - 10)
    tail = 2 / (d + np.sqrt(d * d - 4))
    c, m, r, b = np.vstack([rows, np.ones(4)]).T
    h = k * m - 8 * b - np.r_[1 / c[1:], 1] - np.r_[0, 1 / c[1:]]
    e = k * c[1:] - 8 * r[1:] - 1 / m[1:] - 1 / m[:-1]

    def minimum(d, edge):
        d[-1] -= tail
        matrix = np.diag(d) + np.diag(edge, 1) + np.diag(edge, -1)
        return np.linalg.eigvalsh(matrix)[0]

    return np.array([minimum(h, 1 / c[1:]), minimum(e, 1 / m[1:-1])])


def fit(train, start, fixed, budget=90, *, electric=False, penalties=(0.00025, 0.001, 0.15)):
    if not train or len({s.wave.t for s in train}) != 1:
        raise ValueError("Fit a single medium at a time")
    t = train[0].wave.t
    active = np.ones(9, bool)
    if fixed:
        active[[2, 6]] = False
    if electric:
        active[[1, 2, 5, 6]] = False

    def expand(y):
        x = np.zeros(9)
        x[active] = y
        return x

    baseline = np.stack([s.ref for s in train])
    width = 2 * len(train)

    def residual(y):
        x = expand(y)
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
            100 * np.minimum(margins(rows, t) - 0.025, 0),
            x,
        ]

    lo, hi = np.r_[[-0.42] * 8, -0.04], np.r_[[0.42] * 8, 0.15]
    result = least_squares(
        residual,
        pack(start)[active],
        bounds=(lo[active], hi[active]),
        max_nfev=budget,
        ftol=1e-7,
        xtol=1e-7,
    )
    rows = unpack(expand(result.x))
    if rows.min() < 0.06 or margins(rows, t).min() <= 0:
        raise ArithmeticError("Rejected nonpositive mass or slow stability margin")
    return dict(
        seed=unpack(expand(pack(start)[active])).tolist(),
        bounds=[lo.tolist(), hi.tolist()],
        reason=result.message,
        vacuum_margins=spatial_fit.margins(rows).tolist(),
        components=dict(
            zip(
                ["relative", "worst", "main", "other", "phase", "margin", "regularization"],
                [
                    float(v @ v / 2)
                    for v in np.split(
                        result.fun, [i * width for i in range(1, 6)] + [5 * width + 2]
                    )
                ],
            )
        ),
        penalties=list(penalties),
        rows=rows.tolist(),
        margins=margins(rows, t).tolist(),
        evaluations=result.nfev,
        cost=result.cost,
        converged=result.success,
        training=[s.key for s in train],
    )


def trial(job):
    root, er, family, label, seed = job
    train = [
        Sample(root, c)
        for c in json.loads((root / "plan.json").read_text())
        if c["group"] == "train" and c["er"] == er
    ]
    if len(train) != 28 or len({s.key for s in train}) != 28:
        raise ValueError("Incomplete fit design")
    result = fit(train, np.asarray(seed), family == "fixed", electric=family == "electric")
    print(er, family, label, result["cost"], result["evaluations"], flush=True)
    return f"{er}-{family}-{label}", result


def winner(results, er, family):
    return min(
        (v for k, v in results.items() if k.startswith(f"{er}-{family}-")), key=lambda x: x["cost"]
    )["rows"]


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    pairs = [(er, f) for er in (4, 9) for f in ("free", "fixed")]
    with ProcessPoolExecutor(8) as pool:
        results = dict(
            pool.map(
                trial,
                [
                    (root, e, f, label, seed)
                    for e, f in pairs
                    for label, seed in [("none", WHITNEY), ("vacuum", SPATIAL)]
                ],
            )
        )
        sweep.write_json(root / "seeds.json", results)
        results.update(
            pool.map(
                trial, [(root, e, f, "adjacent", winner(results, 13 - e, f)) for e, f in pairs]
            )
        )
    sweep.write_json(
        out, dict(trials=results, rows={f"{e}-{f}": winner(results, e, f) for e, f in pairs})
    )
