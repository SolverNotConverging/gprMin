"""Compare the seven original stock bins and a fixed grid around the folding peaks."""

import argparse
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd

from . import scattering
from .charts import COLORS, LABELS, ORANGE, heading, plt, save
from .duration_report import receivers
from .factorial_report import resolved
from .finite_report import METHODS, load, table_of_runs
from .stock_band import CLOCKS, DENSE, GRID, ORIGINAL
from .stock_clock import COUNTS
from .window_report import relative


def compare(root, dg):
    ref = root / f"stock-fine-{dg}"
    base, initial = load(ref)
    folder = root / f"stock-band-{dg}"
    with patch.object(scattering, "FREQ", GRID):
        runs, data = load(folder)
    if runs.keys() != base.keys() or len(runs) != 4:
        raise ValueError("Missing original stock comparison")
    checks, tables, arrays = [], [], {}
    which = np.searchsorted(GRID, ORIGINAL)
    for key, info in runs.items():
        case = scattering.Case(**info["case"])
        path = folder / key
        method, target = info["method"], case.target
        for attr in ("dt", "fine_dt", "mesh", "mesh_file_sha256", "steps", "n", "method", "case"):
            if info[attr] != base[key][attr]:
                raise ValueError(f"Unexpected change in {attr} for {key}")
        if info["n"] != COUNTS[dg][target] or not info["frozen_mesh"]:
            raise ValueError("Incorrect fine count or mesh")
        with h5py.File(path / "run.h5") as h:
            if h["dgtd"].attrs["courant"] != dg:
                raise ValueError("Wrong DG Courant factor")
        saved = resolved(path, info, method)
        old = resolved(ref / key, base[key], method)
        if saved != old:
            raise ValueError("Different interface weights or filter")
        field = data[key]
        np.testing.assert_array_equal(field["freq"], GRID)
        tag = dict(dg_courant=dg, target=target, method=method, n=info["n"])
        row = dict(**tag, run=key, batch=folder.name)
        x, y = receivers(path / "run.h5"), receivers(ref / key / "run.h5")
        row["rx_relative_L2"] = relative(x, y)
        for name in ("incident", "far", "rcs", "probes", "mie"):
            row[name + "_relative_L2"] = relative(field[name][which], initial[key][name])
        checks.append(row)
        count = 2 * len(scattering.ANGLE)
        rcs = field["rcs"]
        metrics = pd.DataFrame(
            dict(
                frequency_hz=GRID,
                original=np.isin(GRID, ORIGINAL),
                dense=np.isin(GRID, DENSE),
                incident_power=field["incident_power"],
                total_m2=rcs[:, count:] @ field["weights"] / (4 * np.pi),
            )
        )
        if target == "pec":
            metrics["error"] = scattering.rms_error(
                rcs[:, :count], field["mie"].reshape(len(GRID), count)
            )
        tables.append(metrics.assign(**tag))
        for name in ("far", "incident", "axes", "directions", "mie", "weights", "probes"):
            arrays[f"{dg}_{target}_{method}_{name}"] = field[name]
    frame = table_of_runs(runs).assign(batch=folder.name, dg_courant=dg)
    return frame, pd.DataFrame(checks), pd.concat(tables), arrays


def summary(table, clock):
    rows = []
    for dg in CLOCKS:
        peaks = clock[(clock.target == "pec") & (clock.dg_courant == dg)].set_index("method")
        frequency = peaks.loc["three-row", "local_peak_hz"]
        chosen = DENSE[np.argmin(abs(DENSE - frequency))]
        for method in METHODS:
            part = table[(table.method == method) & (table.dg_courant == dg)]
            ghost = part[part.target == "ghost"].set_index("frequency_hz")
            pec = part[part.target == "pec"].set_index("frequency_hz")
            for frame in (ghost, pec):
                np.testing.assert_array_equal(frame.index, GRID)
            curve = pec.loc[DENSE, "error"]
            original = np.sqrt(np.mean(pec.loc[ORIGINAL, "error"] ** 2))
            np.testing.assert_allclose(original, peaks.loc[method, "band_rms"], rtol=1e-10)
            rows.append(
                dict(
                    dg_courant=dg,
                    method=method,
                    n=peaks.loc[method, "n"],
                    original_rms=original,
                    dense_rms=np.sqrt(np.mean(curve**2)),
                    worst_error=curve.max(),
                    worst_hz=curve.idxmax(),
                    peak_hz=frequency,
                    nearest_hz=chosen,
                    nearest_error=curve.loc[chosen],
                    empty_m2=ghost.loc[chosen, "total_m2"],
                    sphere_m2=pec.loc[chosen, "total_m2"],
                )
            )
    result = pd.DataFrame(rows)
    if not np.isfinite(result.select_dtypes("number")).all().all():
        raise ArithmeticError("Incomplete dense band comparison")
    return result


def plot(table, result, dest):
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.975, top=0.79, bottom=0.17, wspace=0.12, hspace=0.27)
    heading(
        fig,
        "Stock PEC sphere  ·  Sampling the moving peak",
        "Both curves use the same 12.8 ns record. Open circles mark stock frequencies. Dashed lines mark the late peak at the five DG probes.",
    )
    for ax, dg in zip(axes.flat, CLOCKS, strict=True):
        stats = result[(result.dg_courant == dg) & (result.method == "three-row")].iloc[0]
        ax.axvline(stats.peak_hz / 1e9, color=ORANGE, ls="--", lw=1.3)
        for profile in METHODS:
            curve = table[
                (table.target == "pec")
                & (table.dg_courant == dg)
                & (table.method == profile)
                & table.dense
            ]
            ax.plot(
                curve.frequency_hz / 1e9,
                100 * curve.error,
                color=COLORS[profile],
                label=LABELS[profile],
            )
            fixed = curve[curve.original]
            ax.scatter(
                fixed.frequency_hz / 1e9,
                100 * fixed.error,
                edgecolors=COLORS[profile],
                facecolors="white",
                s=30,
                zorder=3,
            )
        ax.set_title(
            f"{int(stats.n)} fine steps   ·   peak {stats.peak_hz / 1e9:.3f} GHz", loc="left"
        )
        ax.set_xlim(3.72, 5.03)
        ax.set_xticks(np.arange(3.75, 5.001, 0.25))
    axes[0, 0].set_ylim(0, 112 * result.worst_error.max())
    for ax in axes[1]:
        ax.set_xlabel("Frequency (GHz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Angular RMS error (%)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
    )
    save(fig, dest, "stock_band")


def report(root, dest):
    runs, checks, metrics, arrays = [], [], [], {}
    for dg in CLOCKS:
        index, reference, table, patterns = compare(root, dg)
        runs.append(index)
        checks.append(reference)
        metrics.append(table)
        arrays.update(patterns)
        print("Verified", dg, "and all original bins", flush=True)
    table = pd.concat(metrics, ignore_index=True)
    result = summary(table, pd.read_csv(dest / "stock_clock.csv"))
    for name, data in (
        ("runs", pd.concat(runs)),
        ("checks", pd.concat(checks)),
        ("metrics", table),
        ("summary", result),
    ):
        data.to_csv(dest / f"stock_band_{name}.csv", index=False)
    np.savez_compressed(dest / "stock_band_patterns.npz", frequency=GRID, **arrays)
    plot(table, result, dest)
    print(
        result[
            ["n", "method", "original_rms", "dense_rms", "worst_error", "worst_hz", "nearest_error"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    report(args.root, args.dest)
