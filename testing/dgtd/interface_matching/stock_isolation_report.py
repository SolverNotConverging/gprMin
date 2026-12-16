"""Compare reciprocal mode blocking with the unmodified public stock profiles."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd

from . import scattering
from .charts import COLORS, VIOLET, ORANGE, heading, plt, save
from .duration_report import receivers
from .factorial import make_case
from .factorial_report import resolved
from .finite_report import verify_mesh
from .scatter_batch import inspect, label
from .stock_band import CLOCKS, GRID, DENSE, ORIGINAL
from .stock_clock import COUNTS
from .stock_fine import START
from .stock_isolation import BLOCK
from .sweep import digest


def read(folder, key, dg, name, record=8):
    manifest = json.loads((folder / "manifest.json").read_text())
    if (
        manifest["status"] != "complete"
        or manifest["failed"]
        or manifest["jobs"].keys() != manifest["completed"].keys()
    ):
        raise ValueError(f"Incomplete batch in {folder}")
    case = make_case("pec", "axial", 90, 2, record)
    path = folder / key
    job = manifest["jobs"][key]
    info = inspect(path, job)
    if (
        info != manifest["completed"][key]
        or scattering.Case(**info["case"]) != case
        or info["n"] != COUNTS[dg]["pec"]
        or not info["frozen_mesh"]
    ):
        raise ValueError("Changed mesh, case, clock or result")
    verify_mesh(path, case, info)
    actual = "three-row" if name in BLOCK else name
    with h5py.File(path / "run.h5") as f:
        a = f["dgtd"].attrs
        if a["courant"] != dg or a["interface_matching"] != actual:
            raise ValueError("Wrong fine rate or public profile")
        if name in BLOCK:
            modes = folder.parent / f"operators/modes/three-row-{dg}/modes.npz"
            if (
                a["experimental_mode_block"] != name
                or len(
                    {
                        digest(modes),
                        a["mode_source_sha256"],
                        info["mode_sha256"],
                        job["mode_sha256"],
                    }
                )
                != 1
                or info["method"] != "isolation-" + name
            ):
                raise ValueError("Incorrect mode intervention")

    with np.load(path / "fields.npz") as f:
        fields = dict(f)
    fresh = scattering.read_result(
        case, path / "run.h5", fields["directions"], np.load(path / "incident.npy"), actual
    )
    for k, v in fresh.items():
        np.testing.assert_allclose(fields[k], v, rtol=1e-12, atol=1e-24)
    np.testing.assert_array_equal(fields["freq"], case.freq)
    return info, fields, receivers(path / "run.h5"), resolved(path, info, actual)


def late(rx, dt, frequency):
    start = int(np.ceil(START / dt))
    samples = np.arange(start, rx.shape[1])
    weights = np.hanning(len(samples))
    z = weights * np.exp(-2j * np.pi * dt * frequency * samples)
    return (rx[:, start:] @ z) / weights.sum()


def rms(values):
    return np.sqrt(np.mean(values**2))


def compare(root, dg, summary, clock):
    case = make_case("pec", "axial", 90, 2, 8)
    prior = root / f"stock-band-{dg}"
    folder = root / f"isolation-{dg}"
    names = list(BLOCK) if dg == 0.75 else ["both"]
    i = int(COUNTS[dg]["pec"])
    f = clock[(clock.target == "pec") & (clock.method == "three-row") & (clock.n == i)]
    (peak,) = f.receiver_peak_hz
    q = summary[(summary.method == "three-row") & (summary.n == i)]
    (worst,) = q.worst_hz
    (j,) = np.flatnonzero(GRID == worst)
    dense = np.isin(GRID, DENSE)
    original = np.isin(GRID, ORIGINAL)
    rows, tables, fields = [], [], {}
    options = {
        "three-row": (prior, label(case) + "-three-row"),
        "none": (prior, label(case) + "-none"),
    }
    options.update({k: (folder, k) for k in names})
    for name, (source, key) in options.items():
        info, d, rx, weights = read(source, key, dg, name)
        if name == "three-row":
            ref = info, d, rx, weights

        base, base_data, base_rx, base_weights = ref
        if any(
            info[k] != base[k]
            for k in ("mesh_file_sha256", "mesh", "dt", "steps", "fine_dt", "case", "backend")
        ):
            raise ValueError("Unpaired stock data")
        if name != "none" and weights != base_weights:
            raise ValueError("Storage or exchange coefficient changed")
        for k in ("incident", "directions", "weights", "axes", "positions", "mie"):
            np.testing.assert_array_equal(d[k], base_data[k])
        if name == "sham":
            np.testing.assert_array_equal(rx, base_rx)
            for k in d:
                np.testing.assert_array_equal(d[k], base_data[k])

        err = scattering.rms_error(
            d["rcs"][:, : 2 * len(scattering.ANGLE)], d["mie"].reshape(len(GRID), -1)
        )
        if name == "three-row":
            if GRID[dense][np.argmax(err[dense])] != worst:
                raise ArithmeticError("Different original matched maximum")
            np.testing.assert_allclose(err[j], q.worst_error.iloc[0], rtol=2e-12)
        amplitude = late(rx, info["dt"], peak)
        if name == "three-row":
            reference_norm = np.linalg.norm(amplitude)
        result = dict(
            dg_courant=dg,
            n=i,
            control=name,
            source=source.name,
            run=key,
            original_rms=rms(err[original]),
            dense_rms=rms(err[dense]),
            worst_error=np.max(err[dense]),
            worst_hz=DENSE[np.argmax(err[dense])],
            matched_max_hz=worst,
            at_matched_max=err[j],
            receiver_peak_hz=peak,
            rx_amplitude=np.linalg.norm(amplitude),
            rx_ratio=np.linalg.norm(amplitude) / reference_norm,
        )
        rows.append(result)
        tables.append(
            pd.DataFrame(dict(n=i, dg_courant=dg, control=name, frequency_hz=GRID, error=err))
        )
        prefix = f"{i}_{name}_"
        fields[prefix + "late"] = amplitude
        for k in ("far", "probes", "incident"):
            fields[prefix + k] = d[k]

        if name in BLOCK:
            result.update(
                adjoint_error=info["adjoint_error"],
                mode_error=info["mode_error"],
                mode_sha256=info["mode_sha256"],
            )
            with np.load(source / key / "modal.npz") as m:
                a, b = m["coordinate"], m["drive"]
                if a.shape != (info["steps"], 2) or b.shape != (2 * len(a), 2):
                    raise ValueError("Incomplete mode histories")
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ArithmeticError("Nonfinite mode history")
                fields[prefix + "coordinate"] = a
                fields[prefix + "drive"] = b
                for k in (0, 1):
                    result[f"coordinate_{k + 1}"] = np.linalg.norm(a[:, k])
                    result[f"drive_{k + 1}"] = np.linalg.norm(b[:, k])
                    if BLOCK[name][k] and not np.linalg.norm(a[:, k]) < 1e-5 * np.linalg.norm(
                        b[:, k]
                    ):
                        raise ArithmeticError("An excluded mode is still excited")
    return pd.DataFrame(rows), pd.concat(tables), fields


def plot(data, dest):
    labels = {
        "none": ("Whitney", COLORS["none"]),
        "three-row": ("Three rows", COLORS["three-row"]),
        "both": ("Both modes blocked", ORANGE),
        "first": ("Mode 1 blocked", VIOLET),
        "second": ("Mode 2 blocked", "#99455c"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.79, bottom=0.19, wspace=0.12, hspace=0.3)
    heading(
        fig,
        "Stock PEC sphere  ·  Blocking individual fast modes",
        "Only the exchange changes. Each clock uses the two modes of its own fast operator. All measurements use the same 12.8 ns window.",
    )

    for ax, n in zip(axes.flat, (18, 20, 24, 36), strict=True):
        for k, (name, color) in labels.items():
            part = data[(data.control == k) & (data.n == n) & (data.frequency_hz >= DENSE[0])]
            if part.empty:
                continue
            ax.plot(
                part.frequency_hz / 1e9,
                100 * part.error,
                color=color,
                label=name,
                ls={"first": "--", "second": ":"}.get(k, "-"),
                lw=1.65,
            )
        ax.set_title(f"{n} fine steps", loc="left")
        ax.set_xlim(3.72, 5.03)
        ax.set_xticks(np.arange(3.75, 5.001, 0.25))
    axes[0, 0].set_ylim(0, 109 * data.error.max())
    for ax in axes[1]:
        ax.set_xlabel("Frequency (GHz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Angular RMS error (%)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.008),
    )
    save(fig, dest, "stock_isolation")


def report(root, dest):
    summary = pd.read_csv(dest / "stock_band_summary.csv")
    clock = pd.read_csv(dest / "stock_clock.csv")
    tables, stats, all_fields = [], [], {}
    with patch.object(scattering, "FREQ", GRID):
        for dg in CLOCKS:
            row, table, fields = compare(root, dg, summary, clock)
            stats.append(row)
            tables.append(table)
            all_fields.update(fields)
    curve, results = pd.concat(tables, ignore_index=True), pd.concat(stats, ignore_index=True)
    if len(results) != 15 or len(curve) != len(GRID) * 15:
        raise ValueError("Incomplete clock comparison")
    results.to_csv(dest / "stock_isolation.csv", index=False)
    curve.to_csv(dest / "stock_isolation_band.csv", index=False)
    np.savez_compressed(dest / "stock_isolation.npz", frequency_hz=GRID, **all_fields)
    plot(curve, dest)
    print(results.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    report(args.root, args.dest)
