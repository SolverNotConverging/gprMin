"""Measure the long stock-record sensitivity of the separate exchange and row changes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .charts import heading, plt, save
from .duration_report import receivers
from .factorial_report import resolved
from .finite_report import load, table_of_runs
from .scatter_batch import label
from .scattering import rms_error
from .stock_factor_windows import NAMES
from .stock_range_report import STYLE
from .window_report import checked, histories, relative
from .window_sweep import stock


def acquire(root, factor):
    folder = root / ("factor-pilot" if factor == 2 else "factor-windows")
    runs, fields = load(folder)
    current = histories(folder, runs, fields, factor)
    jobs = json.loads((folder / "manifest.json").read_text())["jobs"]
    prefix = label(stock("pec", factor)) + "-"
    if set(runs) != {prefix + k for k in NAMES}:
        raise ValueError("Missing stock combination")
    public = root / ("windows-cpu" if factor == 2 else "windows-gpu")
    stock_runs, stock_fields, stock_history = checked(public)
    duration = next(iter(stock_runs.values()))["case"]["record"]
    if duration < factor:
        raise ValueError("Short public record")
    stock_key = label(stock("pec", duration)) + "-"
    controls = root / "stock-controls"
    short_runs, short_fields = load(controls)
    checks = []
    curves = {}
    values = {}
    settings = table_of_runs(runs).set_index("run")
    for name in (*NAMES, "three-row"):
        if name == "three-row":
            path = public
            key = stock_key + name
            info, x, sample = stock_runs[key], stock_fields[key], stock_history[key]
        else:
            path = folder
            key = prefix + name
            if jobs[key]["control"] != name:
                raise ValueError(f"Incorrect control {key}")
            info, x, sample = runs[key], fields[key], current[key]
            settings.loc[key, "control"] = name
        short_key = label(stock("pec", 8)) + "-" + name
        old, d = short_runs[short_key], short_fields[short_key]
        if resolved(path / key, info, name) != resolved(controls / short_key, old, name):
            raise ValueError(f"Changed applied weights or exchange for {key}")
        for k in ("mesh", "mesh_file_sha256", "dt", "fine_dt", "n"):
            if old[k] != info[k] or info[k] != runs[prefix + "none"][k]:
                raise ValueError(f"Changed {k} in {key}")
        for k in ("directions", "freq", "axes", "positions", "weights", "mie"):
            np.testing.assert_array_equal(x[k], d[k])
        take = sample["factor"] <= factor
        for k in ("steps", "factor", "incident"):
            np.testing.assert_array_equal(sample[k][take], current[prefix + "none"][k])
        rx = receivers(path / key / "run.h5")
        small = receivers(controls / short_key / "run.h5")
        count = min(rx.shape[1], small.shape[1])
        result = dict(
            run=key,
            control=name,
            reference=short_key,
            steps=count,
            rx_relative_L2=relative(rx[:, :count], small[:, :count]),
        )
        if factor >= 8:
            (i,) = np.flatnonzero(sample["factor"] == 8)
            if sample["steps"][i] != old["steps"]:
                raise ValueError(f"Different cutoff in {short_key}")
            for k in ("incident", "rcs", "far"):
                result[k + "_relative_L2"] = relative(sample[k][i], d[k])
        if name == "none":
            long = stock_history[stock_key + name]
            original = receivers(public / (stock_key + name) / "run.h5")
            np.testing.assert_array_equal(rx, original[:, : rx.shape[1]])
            for k in ("steps", "factor", "incident", "far", "rcs"):
                np.testing.assert_array_equal(sample[k], long[k][: len(take)])
        checks.append(result)
        truth = x["mie"].reshape(len(x["freq"]), -1)
        n = truth.shape[1]
        curves[name] = rms_error(sample["rcs"][take, :, :n], truth)
        values[name] = sample["far"][take, :, :n]
    values.update(
        incident=sample["incident"][take],
        factor=sample["factor"][take],
        steps=sample["steps"][take],
        frequency=x["freq"],
        mie=truth,
    )
    return settings.reset_index(), pd.DataFrame(checks), curves, values


def comparison(curves, values):
    rows = []
    for name, errors in curves.items():
        for i, factor in enumerate(values["factor"]):
            rows.append(
                pd.DataFrame(
                    dict(
                        control=name,
                        window_ns=factor * 1.6,
                        record=factor,
                        steps=values["steps"][i],
                        frequency_hz=values["frequency"],
                        error=errors[i],
                        gain_pp=100 * (curves["none"][i] - errors[i]),
                    )
                )
            )
    return pd.concat(rows, ignore_index=True)


def plot(curves, values, dest):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.25), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.978, top=0.72, bottom=0.25, wspace=0.19)
    heading(
        fig,
        "Stock sphere  ·  Storage and exchange over time",
        "P2 at full host Courant, 18 fine steps. Fixed rows use the original fitted values. Three rows includes the clock correction.",
    )
    times = values["factor"] * 1.6
    (j,) = np.flatnonzero(values["frequency"] == 4e9)
    for name in ("none", "spatial", "temporal", "combined", "three-row"):
        errors = curves[name]
        label, color = STYLE[name]
        for ax, y in zip(axes, (np.sqrt(np.mean(errors**2, axis=1)), errors[:, j]), strict=True):
            ax.plot(
                times,
                100 * y,
                label=label,
                color=color,
                marker="o",
                ms=3,
                ls="--" if name == "combined" else "-",
            )
    for ax, title in zip(axes, ("Seven frequencies", "4 GHz"), strict=True):
        ax.set_title(title, loc="left")
        ax.set_xscale("log", base=2)
        ticks = 1.6 * 2 ** np.arange(8)
        ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
        ax.set_xlabel("Record length (ns)")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Relative RMS error (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.52, 0.04),
    )
    save(fig, dest, "stock_factor_windows")


def report(root, dest, factor):
    runs, checks, curves, values = acquire(root, factor)
    table = comparison(curves, values)
    if not np.isfinite(table.select_dtypes("number")).all().all():
        raise ArithmeticError("Invalid factorial results")
    dest.mkdir(parents=True, exist_ok=True)
    for suffix, data in (("runs", runs), ("checks", checks), ("windows", table)):
        data.to_csv(dest / f"stock_factor_{suffix}.csv", index=False)
    np.savez_compressed(dest / "stock_factor_windows.npz", **values)
    if factor == 128:
        plot(curves, values, dest)
    for name, errors in curves.items():
        rms = np.sqrt(np.mean(errors**2, axis=1))
        ref = np.sqrt(np.mean(curves["none"] ** 2, axis=1))
        print(
            name,
            int((rms < ref).sum()),
            "of",
            len(rms),
            "last RMS",
            100 * rms[-1],
            "max single-bin error",
            100 * errors.max(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.root, args.dest, 2 if args.pilot else 128)
