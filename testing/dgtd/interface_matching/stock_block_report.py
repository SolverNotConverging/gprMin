"""Compare 4 GHz and the stock 2–5 GHz band at the same acquisition lengths."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import scattering
from .charts import COLORS, LABELS, ORANGE, heading, plt, save
from .stock_band import GRID, ORIGINAL
from .stock_isolation_report import read
from .window_sweep import cutoffs


def powers(far, incident):
    source = np.sum(abs(incident) ** 2, axis=-1)
    if not np.all((source > 0) & (source >= source.max(axis=1, keepdims=True) * 1e-4)):
        raise ArithmeticError("Invalid illumination history")
    return 4 * np.pi * np.sum(abs(far) ** 2, axis=-1) / source[:, :, None]


def checked(root):
    folder = root / "mode-windows"
    with (folder / "manifest.json").open() as stream:
        record = json.load(stream)["jobs"]["both"]["case"]["record"]
    data = read(folder, "both", 0.75, "both", record)
    info, fields, rx, weights = data
    if info["backend"] != "cpu":
        raise ValueError("Expected a CPU reference")
    with np.load(folder / "both" / "prefixes.npz") as f:
        history = dict(f)
    expected = cutoffs(record, info["dt"])
    np.testing.assert_array_equal(history["steps"], list(expected))
    np.testing.assert_array_equal(history["factor"], list(expected.values()))

    for k in ("far", "incident", "rcs"):
        a = history[k]
        if a.shape != (len(expected), *fields[k].shape) or not np.isfinite(a).all():
            raise ValueError("Invalid history")
        np.testing.assert_allclose(a[-1], fields[k], rtol=1e-12, atol=1e-26)
    np.testing.assert_allclose(
        powers(history["far"], history["incident"]), history["rcs"], rtol=2e-12, atol=1e-28
    )

    shorter = root / "isolation-0.75"
    with patch.object(scattering, "FREQ", GRID):
        old, d, y, previous = read(shorter, "both", 0.75, "both")
    if (
        any(old[k] != info[k] for k in ("mesh", "mesh_file_sha256", "dt", "fine_dt", "mode_sha256"))
        or weights != previous
    ):
        raise ValueError("Changed inputs in the long acquisition")
    np.testing.assert_array_equal(y, rx[:, : y.shape[1]])
    (idx,) = np.flatnonzero(history["factor"] == 8)
    bins = np.searchsorted(GRID, ORIGINAL)
    for k in ("far", "incident", "rcs"):
        np.testing.assert_array_equal(history[k][idx], d[k][bins])
    with (
        np.load(shorter / "both" / "modal.npz") as early,
        np.load(folder / "both" / "modal.npz") as full,
    ):
        for k, factor in (("coordinate", 1), ("drive", 2)):
            a = full[k]
            if a.shape != (info["steps"] * factor, 2) or not np.isfinite(a).all():
                raise ValueError(f"Incomplete modal history {k}")
            np.testing.assert_array_equal(early[k], a[: len(early[k])])
            history[k] = a
        ratio = np.linalg.norm(full["coordinate"], axis=0) / np.linalg.norm(full["drive"], axis=0)
        if not np.all(ratio < 1e-4):
            raise ArithmeticError("An isolated mode grew")
        print("Blocked coordinate to drive norm ratio", ratio)
    return info, fields, history


def series(dest, info, fields, h):
    total = len(h["steps"])
    truth = fields["mie"].reshape((len(ORIGINAL), -1))
    count = truth.shape[1]
    rows = []
    references = pd.read_csv(dest / "stock_windows.csv")
    runs = pd.read_csv(dest / "stock_window_runs.csv")
    with np.load(dest / "stock_window_patterns.npz") as old:
        np.testing.assert_array_equal(old["step"][:total], h["steps"])
        np.testing.assert_array_equal(old["frequency"], fields["freq"])
        np.testing.assert_allclose(old["mie"], truth, rtol=2e-12)
        for method in ("none", "three-row", "both"):
            if method != "both":
                row = runs[(runs.target == "pec") & (runs.method == method)].iloc[0]
                if (
                    row.mesh_hash != info["mesh"]
                    or row.mesh_file_sha256 != info["mesh_file_sha256"]
                    or row.n != info["n"]
                ):
                    raise ValueError("Changed reference mesh or fine count")
                np.testing.assert_allclose(row["dt"], info["dt"], rtol=1e-13, atol=0)
                inc = old["pec_" + method + "_inc"][:total]
                for a, b in zip(inc, h["incident"], strict=True):
                    if not np.linalg.norm(a - b) < 1e-10 * np.linalg.norm(b):
                        raise ArithmeticError("Different incident fields")
                cuts = powers(old["pec_" + method][:total], inc)
            else:
                cuts = h["rcs"][:, :, :count]
            for i, (n, factor) in enumerate(zip(h["steps"], h["factor"], strict=True)):
                err = scattering.rms_error(cuts[i], truth)
                if method != "both":
                    a = references[
                        (references.method == method)
                        & (references.target == "pec")
                        & (references.steps == n)
                    ]
                    np.testing.assert_array_equal(a.frequency_hz, ORIGINAL)
                    np.testing.assert_allclose(err, a.error, rtol=1e-12)
                if not np.isfinite(err).all():
                    raise ArithmeticError("Nonfinite pattern error")

                row = dict(
                    control=method,
                    steps=n,
                    record=factor,
                    window_ns=1.6 * factor,
                    band_rms=np.sqrt(np.mean(err**2)),
                    err_4ghz=err[ORIGINAL == 4e9].item(),
                    max_error=np.max(err),
                    worst_hz=ORIGINAL[err.argmax()],
                )
                row.update(
                    {f"error_{f * 1e-9:g}GHz": v for f, v in zip(ORIGINAL, err, strict=True)}
                )
                rows.append(row)
    return pd.DataFrame(rows)


def plot(data, dest):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.65))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.71, bottom=0.23, wspace=0.19)
    heading(
        fig,
        "Stock PEC sphere  ·  Late fields with two modes blocked",
        "All cases use 18 fine steps. The blocked run removes exchange with the selected modes at both the kick and readout.",
    )
    for ax, metric, title in zip(
        axes, ("band_rms", "err_4ghz"), ("Original seven frequencies", "4 GHz"), strict=True
    ):
        for name in ("none", "three-row", "both"):
            a = data[data.control == name]
            ax.plot(
                a.window_ns,
                100 * a[metric],
                marker="o",
                ms=3,
                lw=1.35,
                label="Both modes blocked" if name == "both" else LABELS[name],
                color=ORANGE if name == "both" else COLORS[name],
            )
        ax.set_xscale("log", base=2)
        ticks = a.window_ns[a.record.isin([1, 2, 4, 8, 16, 32, 64, 128])]
        ax.set_xticks(ticks, labels=[f"{x:g}" for x in ticks])
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Acquisition (ns)")
        ax.set_ylabel("Angular RMS error (%)")

    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3
    )
    save(fig, dest, "stock_block_windows")


def report(root, dest):
    info, fields, h = checked(root)
    results = series(dest, info, fields, h)
    results.to_csv(dest / "stock_block_windows.csv", index=False)
    np.savez_compressed(
        dest / "stock_block_windows.npz",
        frequency_hz=ORIGINAL,
        mie=fields["mie"],
        directions=fields["directions"],
        **h,
    )
    plot(results, dest)
    print(
        results[results.record.isin([1, 2, 4, 8, 16, 32, 64, 128])]
        .iloc[:, :8]
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    report(args.root, args.dest)
