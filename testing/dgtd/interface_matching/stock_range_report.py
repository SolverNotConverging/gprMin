"""Recheck the stock controls with a common 25 MHz increment across 2–5 GHz."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import scattering
from .charts import BLUE, INK, ORANGE, TEAL, VIOLET, heading, plt, save
from .duration_report import receivers
from .factorial import make_case
from .factorial_report import resolved
from .finite_report import load, integrate, table_of_runs
from .scatter_batch import label
from .stock_band import GRID as OVERLAP, ORIGINAL
from .stock_range import GRID, NAMES

STYLE = {
    "none": ("Whitney", INK),
    "three-row": ("Three rows", TEAL),
    "temporal": ("Reduced exchange", ORANGE),
    "spatial": ("Fixed rows", BLUE),
    "combined": ("Fixed rows + reduced exchange", VIOLET),
}


def verify(folder, old, key, control, info, data, base, earlier, frequency):
    for k in (
        "case",
        "method",
        "backend",
        "mesh",
        "mesh_file_sha256",
        "dt",
        "fine_dt",
        "n",
        "steps",
    ):
        if info[k] != base[k]:
            raise ValueError(f"Changed {k} in {folder}/{key}")
    if resolved(folder / key, info, control) != resolved(old / key, base, control):
        raise ValueError("Changed storage or exchange")
    x, y = receivers(folder / key / "run.h5"), receivers(old / key / "run.h5")
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(data["freq"], GRID)
    np.testing.assert_array_equal(earlier["freq"], frequency)
    for name in ("directions", "axes", "weights", "positions"):
        np.testing.assert_array_equal(data[name], earlier[name])
    result = dict(batch=folder.name, run=key, reference=old.name, frequency_count=len(frequency))
    which = np.searchsorted(GRID, frequency)
    np.testing.assert_array_equal(GRID[which], frequency)

    for name in ("far", "mie", "probes", "incident", "rcs"):
        actual, reference = data[name][which], earlier[name]
        diff = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
        if not diff < 1e-10:
            raise ArithmeticError(f"Changed {name} at common bins")
        result[name + "_relative_L2"] = diff
    return result


def acquire(root, order):
    old = root / ("stock-controls" if order == 2 else "stock-order")
    saved, history = load(old)
    if order == 2:
        alt = root / "stock-band-0.75"
        with patch.object(scattering, "FREQ", OVERLAP):
            previous, controls = load(alt)
    measured = {}
    checks, tables = [], []
    for target in ("pec", "ghost"):
        folder = root / f"stock-range-p{order}-{target}"
        with patch.object(scattering, "FREQ", GRID):
            runs, arrays = load(folder)
        case = make_case(target, "axial", 90, order, 8)
        names = NAMES[order]
        if set(runs) != {label(case) + "-" + name for name in names}:
            raise ValueError("Missing control")
        table = table_of_runs(runs).set_index("run")
        for name in names:
            key = label(case) + "-" + name
            x, r = arrays[key], runs[key]
            checks.append(verify(folder, old, key, name, r, x, saved[key], history[key], ORIGINAL))
            if order == 2 and name in ("none", "three-row"):
                checks.append(
                    verify(folder, alt, key, name, r, x, previous[key], controls[key], OVERLAP)
                )
            table.loc[key, "control"] = name
            measured[target, name] = x
        tables.append(table.reset_index().assign(batch=folder.name))
        print("Verified", folder.name, flush=True)
    return measured, checks, pd.concat(tables, ignore_index=True)


def compare(data, order):
    tables, summary, archive = [], [], {}
    n = 2 * len(scattering.ANGLE)
    original = np.isin(GRID, ORIGINAL)
    for name in NAMES[order]:
        sphere, empty = data["pec", name], data["ghost", name]
        reference = data["pec", "none"]
        for d in (sphere, empty):
            for k in ("freq", "mie", "weights", "directions", "axes", "positions", "incident"):
                np.testing.assert_array_equal(d[k], reference[k])
        truth = sphere["mie"].reshape(len(GRID), -1)
        error = scattering.rms_error(sphere["rcs"][:, :n], truth)
        leakage = integrate(empty)
        if name == "none":
            whitney = error
            base = leakage
        gain = 10 * np.log10(base / leakage)
        tags = dict(order=order, control=name)
        table = pd.DataFrame(
            dict(
                **tags,
                frequency_hz=GRID,
                original=original,
                error=error,
                empty_m2=leakage,
                empty_gain_dB=gain,
                gain_pp=100 * (whitney - error),
                incident_power=sphere["incident_power"],
                sphere_m2=integrate(sphere),
            )
        )
        if not np.isfinite(table.select_dtypes("number")).all().all():
            raise ArithmeticError("Invalid dense band")
        tables.append(table)
        for which, mask in (("stock", original), ("full", np.ones_like(original))):
            e = error[mask]
            f = GRID[mask]
            delta = 100 * (whitney[mask] - e)
            summary.append(
                dict(
                    **tags,
                    grid=which,
                    samples=len(e),
                    wins=(delta > 0).sum(),
                    rms=np.sqrt(np.mean(e**2)),
                    median=np.median(e),
                    worst=e.max(),
                    worst_hz=f[e.argmax()],
                    worst_gain_pp=delta.min(),
                    worst_gain_hz=f[delta.argmin()],
                    median_empty_gain_dB=np.median(gain[mask]),
                    empty_wins=(gain[mask] > 0).sum(),
                )
            )

        for t, d in (("pec", sphere), ("ghost", empty)):
            for k in ("far", "probes", "incident"):
                archive[f"p{order}_{name}_{t}_{k}"] = d[k]
        for k in ("axes", "weights", "directions", "positions", "mie"):
            archive[k] = sphere[k]
    return pd.concat(tables, ignore_index=True), summary, archive


def plot(rows, dest):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.9), sharex=True, sharey=True)
    fig.subplots_adjust(top=0.79, bottom=0.135, left=0.08, right=0.97, wspace=0.12, hspace=0.4)
    heading(
        fig,
        "Stock PEC sphere  ·  Full 2–5 GHz range",
        "Angular error at 25 MHz intervals. Circles mark the seven original samples. Each acquisition lasts 12.8 ns.",
    )
    groups = [
        (2, "Public profiles", ["three-row"]),
        (3, "Public profiles", ["three-row"]),
        (2, "Individual changes", ["temporal", "spatial"]),
        (2, "Combined changes", ["combined", "three-row"]),
    ]
    for ax, (order, title, names) in zip(axes.flat, groups, strict=True):
        for k in ["none", *names]:
            y = rows[(rows.order == order) & (rows.control == k)]
            label, color = STYLE[k]
            ax.plot(y.frequency_hz / 1e9, 100 * y.error, label=label, color=color, lw=1.35)
            orig = y[y.original]
            ax.scatter(
                orig.frequency_hz / 1e9,
                100 * orig.error,
                facecolor="white",
                edgecolor=color,
                s=18,
                zorder=4,
            )
        ax.set_title(f"P{order}  ·  {title}", loc="left")
        ax.set_xlim(1.95, 5.05)
        ax.set_xticks(np.arange(2, 5.01, 0.5))
        ax.legend(loc="upper left", fontsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Angular RMS error (%)")
    for ax in axes[1]:
        ax.set_xlabel("Frequency (GHz)")
    axes[0, 0].set_ylim(0, 112 * rows.error.max())
    save(fig, dest, "stock_range")


def report(root, dest):
    runs, checks, tables, stats, all_arrays = [], [], [], [], {}
    for order in NAMES:
        data, verified, details = acquire(root, order)
        table, summary, arrays = compare(data, order)
        for k in set(all_arrays) & set(arrays):
            np.testing.assert_array_equal(all_arrays[k], arrays[k])
        runs.append(details)
        checks.extend(verified)
        all_arrays.update(arrays)
        tables.append(table)
        stats.extend(summary)
    summary = pd.DataFrame(stats)
    results = pd.concat(tables, ignore_index=True)
    if len(checks) != 18 or len(results) != 7 * 121:
        raise ArithmeticError("Missing acquisition or control")
    for name, table in (
        ("runs", pd.concat(runs)),
        ("checks", pd.DataFrame(checks)),
        ("summary", summary),
        ("metrics", results),
    ):
        table.to_csv(dest / f"stock_range_{name}.csv", index=False)
    np.savez_compressed(dest / "stock_range_patterns.npz", frequency_hz=GRID, **all_arrays)
    plot(results, dest)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    report(args.root, args.dest)
