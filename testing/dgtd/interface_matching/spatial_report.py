"""Index full-step spatial checks and compare against the frozen Whitney records."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.constants import c

from . import flux_closure, spatial_boxes, window_sweep
from .charts import INK, TEAL, heading, plt, save
from .scattering import ANGLE, rms_error
from .spatial_fit import DATA
from .window_report import histories


def paired(root, dest):
    stock = pd.read_csv(DATA / "stock_range_metrics.csv")
    stock = stock[(stock.order == 2) & (stock.control == "none")].sort_values("frequency_hz")
    controls = pd.read_csv(DATA / "control_errors.csv")
    controls = controls[(controls.order == 2) & (controls.control == "none")]
    dimensions = ["band", "direction", "psi", "frequency_hz"]
    combined = []
    for target in ("pec", "ghost"):
        frame = pd.read_csv(root / "paired" / f"{target}.csv")
        metrics = frame.pivot(index=dimensions, columns="method", values="value")
        if (
            set(metrics.columns) != set(spatial_boxes.METHODS)
            or len(metrics) != 139
            or not np.isfinite(metrics).all().all()
        ):
            raise ValueError("Incomplete PEC or control pairs")
        for key in ["mesh", "backend", "steps", "n"]:
            if frame.groupby(dimensions)[key].nunique().ne(1).any():
                raise ValueError(f"Mismatched {key}")
        primary = metrics.loc["stock"].reset_index()
        np.testing.assert_array_equal(primary.frequency_hz, stock.frequency_hz)
        np.testing.assert_allclose(
            primary.none, stock.error if target == "pec" else stock.empty_m2, rtol=1e-8
        )
        earlier = controls.set_index(dimensions[1:]).sort_index()
        coarse = metrics.loc["coarse"]
        np.testing.assert_allclose(
            coarse.index.get_level_values("frequency_hz"),
            earlier.index.get_level_values("frequency_hz"),
        )
        if list(coarse.index.droplevel(2)) != list(earlier.index.droplevel(2)):
            raise ValueError("Different directions")
        np.testing.assert_allclose(
            coarse.none, earlier.rms if target == "pec" else earlier.empty_m2, rtol=1e-8
        )
        combined.append(frame.assign(target=target))
    pd.concat(combined, ignore_index=True).to_csv(dest / "boxes.csv", index=False)


def late(root, dest):
    case = window_sweep.stock("pec", 128)
    folder = root / "late"
    mesh = DATA / "meshes/stock-pec-standard-h8.npz"
    info = spatial_boxes.verify(folder, case, "spatial-only", mesh)
    old = pd.read_csv(DATA / "stock_window_runs.csv")
    ref = old[(old.target == "pec") & (old.method == "none")].iloc[0]
    if (
        ref.mesh_hash != info["mesh"]
        or ref.n != info["n"]
        or ref.mesh_file_sha256 != info["mesh_file_sha256"]
    ):
        raise ValueError("Different Whitney inputs")
    with np.load(folder / "fields.npz", allow_pickle=False) as z:
        fields = dict(z)
    h = histories(root, {"late": info}, {"late": fields}, 128)["late"]
    f = fields["freq"]
    truth = fields["mie"].reshape(len(f), -1)
    cuts = h["rcs"][:, :, : 2 * len(ANGLE)]
    errors = rms_error(cuts, truth)
    runs = pd.read_csv(DATA / "stock_windows.csv")
    runs = runs[(runs.target == "pec") & (runs.record <= 128)]
    keys = ["record", "steps", "frequency_hz"]
    table = runs.pivot(index=keys, columns="method", values="error").reset_index()
    np.testing.assert_array_equal(table.record, np.repeat(h["factor"], len(f)))
    np.testing.assert_array_equal(table.steps, np.repeat(h["steps"], len(f)))
    np.testing.assert_array_equal(table.frequency_hz, np.tile(f, len(h["steps"])))
    table["window_ns"] = 1.6 * table.record
    table["spatial-only"] = errors.ravel()
    dense = pd.read_csv(dest / "boxes.csv")
    overlap = dense[
        (dense.method == "spatial-only")
        & (dense.band == "stock")
        & (dense.target == "pec")
        & dense.frequency_hz.isin(f)
    ]
    np.testing.assert_allclose(
        table.loc[table.record == 8, "spatial-only"],
        overlap.sort_values("frequency_hz").value,
        rtol=1e-10,
    )
    table.to_csv(dest / "windows.csv", index=False)
    np.savez_compressed(
        dest / "windows.npz",
        freq=f,
        angle_deg=ANGLE,
        truth=truth,
        far=h["far"][:, :, : 2 * len(ANGLE)],
        incident=h["incident"],
        steps=h["steps"],
        factor=h["factor"],
    )


def cavities(root, dest):
    folder = root / "cavities"
    flux_closure.report(folder, dest, None)
    meta = json.loads((folder / "manifest.json").read_text())
    entries = []
    for key, result in meta["completed"].items():
        job = meta["jobs"][key]
        # The closed-cavity driver uses a 3 mm cubic Yee grid.
        np.testing.assert_allclose(result["host_dt"] * c * np.sqrt(3) / 0.003, 1, rtol=1e-10)
        entries.append(
            dict(
                case=job["case"],
                method=job["method"],
                **{
                    k: result[k]
                    for k in (
                        "n",
                        "steps",
                        "mesh",
                        "host_dt",
                        "max_drift",
                        "peak_field_ratio",
                        "backend",
                    )
                },
            )
        )
    df = pd.DataFrame(entries)
    if (
        len(df) != 14
        or df.groupby("case").mesh.nunique().ne(1).any()
        or df.groupby("case").n.nunique().ne(1).any()
    ):
        raise ValueError("Different cavity meshes or clocks")
    df.to_csv(dest / "cavities.csv", index=False)


def plot(dest):
    probe = pd.read_csv(dest / "probe.csv")
    box = pd.read_csv(dest / "boxes.csv")
    stock = box[(box.band == "stock") & (box.target == "pec")]
    windows = pd.read_csv(dest / "windows.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6))
    fig.subplots_adjust(top=0.81, bottom=0.12, left=0.095, right=0.964, wspace=0.26, hspace=0.51)
    heading(
        fig,
        "Spatial matching at full Courant",
        "P3 planar reflection at 6 cells per wavelength and P2 scattering from a perfectly conducting sphere.",
        0.07,
    )
    for ax, pol in zip(axes[0], ["TE", "TM"]):
        data = probe[
            (probe.series == "clock probe") & (probe.host_courant_factor == 1) & (probe.pol == pol)
        ]
        ax.set_title(f"{pol} reflection at 45° azimuth", loc="left")
        ax.plot(data.theta_deg, data.whitney_dB, color=INK, label="Whitney")
        ax.plot(data.theta_deg, data.corrected_dB, color=TEAL, label="Spatial only")
        ax.set_xlabel("Incidence angle (degrees)")
        ax.set_ylabel("Reflected power (dB)")
    ax, bx = axes[1]
    ax.set_title("Stock sphere after 12.8 ns", loc="left")
    bx.set_title("Stock sphere over time", loc="left")
    for method, color in [("none", INK), ("spatial-only", TEAL)]:
        frame = stock[stock.method == method].sort_values("frequency_hz")
        ax.plot(frame.frequency_hz / 1e9, 100 * frame.value, color=color)
        rms = windows[method].pow(2).groupby(windows.window_ns).mean().pow(0.5)
        bx.plot(rms.index, 100 * rms, ".-", color=color)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Angular error (%)")
    bx.set_xlabel("Acquisition length (ns)")
    bx.set_ylabel("Seven-frequency RMS error (%)")
    bx.set_xscale("log", base=2)
    ticks = [1.6, 6.4, 25.6, 102.4, 204.8]
    bx.set_xticks(ticks, labels=[str(t) for t in ticks])
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.013),
    )
    save(fig, dest, "full_courant")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.root:
        paired(args.root, args.dest)
        late(args.root, args.dest)
        cavities(args.root, args.dest)
    plot(args.dest)
