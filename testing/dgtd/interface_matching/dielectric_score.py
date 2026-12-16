"""Score frozen rows and a quadratic in local T, without tuning on holdouts."""

import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import BarycentricInterpolator, PchipInterpolator

from gprMax.dgtd.matching import SPATIAL, WHITNEY

from . import dielectric_maps, modal, strip, sweep
from .dielectric_fit import Sample, margins
from .spatial_fit import pack, unpack


def profile(table, er, family):
    if er in (4, 9):
        return np.asarray(table[f"{int(er)}-{family}"])
    if er == 1:
        return SPATIAL
    anchors = np.stack([SPATIAL, table["4-" + family], table["9-" + family]])
    return BarycentricInterpolator([1, 0.5, 1 / 3], anchors, wi=[3, -12, 9])(1 / np.sqrt(er))


def bounded(table, er, family):
    """Shape-preserving interpolation of independent coordinates vs normalized T squared."""
    if er < 1:
        raise ValueError("Require er >= 1")
    if er in (1, 4, 9):
        return profile(table, er, family)
    anchors = [WHITNEY, table["9-" + family], table["4-" + family], SPATIAL]
    return unpack(
        PchipInterpolator([0, 1 / 9, 1 / 4, 1], np.stack([pack(np.array(v)) for v in anchors]))(
            1 / er
        )
    )


def transition():
    for er in (1.44, 3.0625, 5.29, 5.76, 6.76, 7.84, 10.24, 14.44):
        for j, n in enumerate((10, 8, 6)):
            for k, (a, p) in enumerate(
                [(0, 0), (35, 0), (50, 22.5), (55, 45), (65, 45), (70, 0), (75, 22.5)]
            ):
                yield dielectric_maps.case(er, f"T{j}{k}", n, a, p, "transition")


def extra():
    for er in (2, 2.25, 6.25, 12, 16):
        for j, n in enumerate((10, 8, 6)):
            for k, (a, p) in enumerate(
                [(0, 0), (30, 0), (45, 45), (55, 45), (65, 22.5), (70, 0), (75, 45)]
            ):
                yield dielectric_maps.case(
                    er, f"X{j}{k}", n, a, p, "interior" if er < 9 else "extrapolation"
                )


def score(root, out, c, table):
    s = Sample(root, c)
    w = s.wave
    records = []
    arrays = {}
    arms = [("none", WHITNEY), ("vacuum", SPATIAL)] + [
        (f, profile(table, c["er"], f)) for f in ("free", "fixed")
    ]
    if "4-electric" in table:
        arms = [("none", WHITNEY)] + [
            (f, profile(table, c["er"], f)) for f in ("free", "fixed", "electric")
        ]
    elif c["group"] == "transition":
        arms.extend(("bounded-" + f, bounded(table, c["er"], f)) for f in ("free", "fixed"))
    for arm, rows in arms:
        if rows.min() <= 0 or margins(rows, w.t).min() <= 0:
            raise ValueError("Unsafe rows")
        values = s.evaluate(rows)
        n, alpha, bound = modal.clock(w, rows, 1)
        r, f = modal.response(w, rows, alpha, s.g, s.lift)
        p = modal.power(w, s.g, f)
        balance = 1 - values[0] - p.sum(axis=0)
        port, samples = strip.fine_period(w, rows, alpha, s.g, s.lift)
        sr, sf, diag, _ = strip.measure(w, rows, port, samples)
        error = max(abs(sr - r).max(), abs(sf - f).max())
        if not (
            np.isfinite(values).all()
            and values[0].min() > 0
            and abs(balance).max() < 1e-5
            and p.min() >= -2e-7
            and values[1].min() >= -2e-7
            and (values[1] - p[0]).max() < 1e-5
            and error < 1e-8
            and diag["fit_condition"] < 1e6
        ):
            raise ArithmeticError((arm, error, balance, values))
        arrays.update({arm + "_R": r, arm + "_F": f, arm + "_P": p})
        for i, pol in enumerate(("TM", "TE")):
            power, main, other, phase = values[:, i]
            records.append(
                dict(
                    **c,
                    arm=arm,
                    pol=pol,
                    n=n,
                    alpha=alpha,
                    bound=bound,
                    T=w.t,
                    propagates=s.propagates,
                    pooled=bool(c["theta_deg"]) or pol == "TE",
                    power=power,
                    reflection_dB=10 * np.log10(power),
                    gain_dB=10 * np.log10(s.ref[0, i] / power),
                    P_main=main,
                    gain_pp=100 * (main - s.ref[1, i]),
                    P_other=other,
                    phase=phase,
                    balance=balance[i],
                    strip_error=error,
                )
            )
    path = out / (s.key + ".npz")
    np.savez_compressed(path, **arrays)
    return records, sweep.digest(path)


if __name__ == "__main__":
    root, out, fits = map(Path, sys.argv[1:4])
    out.mkdir()
    table = json.loads(fits.read_text())["rows"]
    jobs = (
        list(transition())
        if "transition" in sys.argv
        else list(extra())
        if "extra" in sys.argv
        else json.loads((root / "plan.json").read_text())
    )
    sweep.write_json(out / "plan.json", jobs)
    ledger = dict(fits=sweep.digest(fits), completed={}, failed={})
    records = []
    with ProcessPoolExecutor(6) as pool:
        futures = {pool.submit(score, root, out, c, table): c["case_id"] for c in jobs}
        for task in as_completed(futures):
            key = futures[task]
            try:
                data, sha = task.result()
                records.extend(data)
                ledger["completed"][key] = sha
            except Exception:
                ledger["failed"][key] = traceback.format_exc()
            print(key, len(ledger["completed"]), len(ledger["failed"]), flush=True)
            sweep.write_json(out / "manifest.json", ledger)
    pd.DataFrame(records).sort_values(["case_id", "arm", "pol"]).to_csv(
        out / "scores.csv.gz", index=False
    )
    if ledger["failed"]:
        raise RuntimeError("See manifest")
