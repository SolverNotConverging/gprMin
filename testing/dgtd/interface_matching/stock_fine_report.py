"""Audit the spectrum that folds onto 4 GHz at the stock sphere's host clock."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .charts import BLUE, BRICK, INK, ORANGE, TEAL, heading, plt, save
from .duration_report import receivers
from .factorial_report import relative, resolved
from .finite_report import load
from .scattering import ANGLE, rms_error
from .stock_fine import START, TONE, VARIANTS


def direct(history, dt, n, frequencies):
    """Compute the DFT one frequency at a time from the uncompressed fine time series."""
    ticks, channels = history.shape
    steps = ticks // n
    first = int(np.ceil(START / dt))
    if channels != 96 or ticks != n * steps or len(frequencies) != n:
        raise ValueError("Missing raw fine-time samples")
    taper = np.zeros(steps)
    taper[first:] = np.hanning(steps - first)
    window = np.repeat(taper, n)
    window /= window.sum()
    time = (np.arange(ticks) + 1) * (dt / n)
    kernel = np.exp(-2j * np.pi * np.outer(frequencies, time)) * window
    return kernel @ history


def rms(values, mass, determinant):
    """Spatial RMS of the E vector with exact tetrahedral mass integration."""
    inner = (values.conj() * (mass @ values)).sum(axis=(-2, -1))
    volume = determinant.sum() * mass.sum()
    squared = (inner @ determinant) / volume
    np.testing.assert_allclose(squared.imag, 0, atol=1e-16)
    if not (squared.real > 0).all():
        raise ArithmeticError("Invalid electric norm")
    return np.sqrt(squared.real)


def analyze(path, info, control, fields):
    with np.load(path / "fine.npz", allow_pickle=False) as f:
        data = dict(f)
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ArithmeticError("Nonfinite observations")
    n, steps, dt = info["n"], info["steps"], info["dt"]
    a, e, q = (data[k] for k in ("electric", "edge", "q"))
    m, d = data["mass"], data["determinant"]
    tets, edges = data["tets"], data["edges"]
    if (
        data["steps"] != steps
        or data["dt"] != dt
        or data["n"] != n
        or data["tone"] != TONE
        or data["start"] != START
        or a.shape != (n, info["tets"], len(m), 3)
        or e.shape != (n, len(data["edge_ids"]))
        or data["history"].shape != (steps * n, 96)
        or len(np.unique(data["edge_ids"])) != e.shape[1]
        or np.min(d) <= 0
        or np.linalg.eigvalsh(m).min() <= 0
    ):
        raise ValueError("Invalid fine sample geometry or clock")
    np.testing.assert_array_equal(q, np.rint(np.fft.fftfreq(n) * n))
    frequency = TONE + q / dt
    np.testing.assert_array_equal(data["frequency"], frequency)
    fields_q = np.hstack([a[:, tets, 0, :].reshape(n, -1), e[:, edges]])
    reference = direct(data["history"], dt, n, frequency)
    error = relative(fields_q, reference)
    if not error < 1e-8:
        raise ArithmeticError(f"Direct fine transform disagrees for {path} by {error}")
    volume_rms = rms(a, m, d)
    edge_rms = np.linalg.norm(e, axis=1) / np.sqrt(e.shape[1])
    amplitudes = {"volume": volume_rms, "edge": edge_rms}
    case = info["case"]
    meta = dict(
        run=path.name,
        target=case["target"],
        order=case["order"],
        control=control,
        dt=dt,
        n=n,
        steps=steps,
        fine_dt=info["fine_dt"],
        direct_relative_L2=error,
    )
    if case["target"] == "pec":
        j = int(np.flatnonzero(fields["freq"] == TONE).item())
        result = fields["rcs"][j, : 2 * len(ANGLE)]
        meta["error_at_4GHz"] = rms_error(result, fields["mie"][j].ravel())
    summary = dict(
        **meta,
        volume_host_rms=float(rms(a.sum(axis=0), m, d)),
        edge_host_rms=np.linalg.norm(e.sum(axis=0)) / np.sqrt(e.shape[1]),
    )
    components = dict(q=q, frequency_hz=frequency)
    for location, value in amplitudes.items():
        components[location + "_rms"] = value
        components[location + "_fraction"] = value**2 / (value @ value)
        dominant = int(value.argmax())
        summary.update(
            {
                location + "_fundamental_rms": value[0],
                location + "_folded_fraction": components[location + "_fraction"][1:].sum(),
                location + "_max_q": int(q[dominant]),
                location + "_max_hz": frequency[dominant],
                location + "_max_rms": value[dominant],
            }
        )
    return summary, pd.DataFrame(components).assign(**meta)


def verify(folder, records, fields, ordinary):
    """Every sampled run must reproduce an otherwise identical unobserved run."""
    unobserved, reference = load(ordinary)
    jobs = json.loads((folder / "manifest.json").read_text())["jobs"]
    summaries, components = [], []
    for key, info in records.items():
        record = unobserved[key]
        for field in ("case", "n", "backend", "dt", "fine_dt", "mesh", "steps", "mesh_file_sha256"):
            if info[field] != record[field]:
                raise ValueError(f"Wrong reference {field} for {key}")
        if info["backend"] != "cpu" or not info["frozen_mesh"]:
            raise ValueError("Expected CPU runs with frozen connectivity")
        for k in ("incident", "far", "probes", "rcs"):
            np.testing.assert_array_equal(fields[key][k], reference[key][k])
        np.testing.assert_array_equal(
            receivers(folder / key / "run.h5"), receivers(ordinary / key / "run.h5")
        )
        name = jobs[key]["control"]
        resolved(folder / key, info, name)
        row, bins = analyze(folder / key, info, name, fields[key])
        summaries.append(row)
        components.append(bins)
    return pd.DataFrame(summaries), pd.concat(components, ignore_index=True)


def plot(frame, dest):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.74, bottom=0.23, wspace=0.20)
    fs = 1e-9 / frame["dt"].iloc[0]
    heading(
        fig,
        "Stock PEC sphere  ·  Frequencies seen as 4 GHz on the host",
        f"Each point samples 4 GHz + q × {fs:.3f} GHz on the fine clock. A common Hann window covers 3.2–12.8 ns.",
    )
    styles = [
        ("none", "Whitney", INK, "o"),
        ("temporal", "Exchange only", ORANGE, "s"),
        ("spatial", "Rows only", BLUE, "^"),
        ("combined", "Fixed pair", BRICK, "+"),
        ("three-row", "Clock rule", TEAL, "x"),
    ]
    for ax, location, title in zip(axes, ("volume", "edge"), ("DG volume", "Shared edges")):
        for control, label, color, marker in styles:
            values = frame[(frame.control == control) & (frame.target == "pec")].sort_values("q")
            ax.semilogy(
                values.q,
                values[location + "_rms"],
                marker=marker,
                color=color,
                label=label,
                lw=1.15,
                ls="--" if control == "combined" else "-",
            )
        ax.set_title(title, loc="left")
        ax.set_xlabel("Fold index q")
        ax.set_xticks([-9, -6, -3, -1, 0, 1, 3, 6, 8])
    axes[0].set_ylabel("RMS electric amplitude (V/m)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.51, 0.03),
    )
    save(fig, dest, "stock_fine")


def spatial(folder, summary, dest):
    """Localize the late electric amplitudes in the two dominant fine bins."""
    import h5py
    from matplotlib.collections import PolyCollection

    arrays, rows = {}, []
    for row in summary.itertuples():
        path = folder / row.run
        with np.load(path / "fine.npz") as q, h5py.File(path / "run.h5") as h:
            electric = q["electric"]
            determinant, mass = q["determinant"], q["mass"]
            np.testing.assert_allclose(mass.sum(), 1 / 6, rtol=1e-14)
            coords = h["dgtd/vertices"][:][h["dgtd/tet"][:]]
            np.testing.assert_allclose(
                abs(np.linalg.det(coords[:, 1:] - coords[:, :1])), determinant, rtol=1e-13
            )
            local = (coords - coords.min(axis=(0, 1))) / float(h.attrs["dx_dy_dz"][0])
            center = local.mean(axis=1)
            outer = np.minimum(center, 16 - center).min(axis=1) < 1
            arrays[row.target + "_center_cells"] = center
            arrays[row.target + "_volume_m3"] = determinant / 6
            for j in (0, -1):
                a = electric[j]
                # The reference mass integrates a unit tetrahedron of volume 1/6.
                squared = (a.conj() * (mass @ a)).real.sum(axis=(1, 2)) * determinant
                np.testing.assert_allclose(
                    np.sqrt(squared.sum() / (determinant.sum() / 6)),
                    rms(a, mass, determinant),
                    rtol=1e-13,
                )
                if not np.isfinite(squared).all() or np.any(squared < 0) or squared.sum() <= 0:
                    raise ArithmeticError("Nonphysical tetrahedral field norm")
                prefix = f"{row.target}_{row.control}_{j}"
                arrays[prefix] = squared
                share = squared / squared.sum()
                top = np.argsort(-share)
                rows.append(
                    dict(
                        target=row.target,
                        control=row.control,
                        q=j,
                        frequency_hz=q["frequency"][j],
                        peak_tet=top[0],
                        peak_fraction=share.max(),
                        top5_fraction=share[top[:5]].sum(),
                        top5_volume_fraction=determinant[top[:5]].sum() / determinant.sum(),
                        outer_fraction=share[outer].sum(),
                        outer_volume_fraction=determinant[outer].sum() / determinant.sum(),
                        effective_volume_fraction=1
                        / ((share**2 / determinant).sum() * determinant.sum()),
                        rms=np.sqrt(squared.sum() / (determinant.sum() / 6)),
                    )
                )
                if row.target == "pec" and row.control == "three-row" and j == -1:
                    faces, values = local, share
    np.savez_compressed(dest / "stock_cells.npz", **arrays)
    pd.DataFrame(rows).to_csv(dest / "stock_localization.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.25), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    heading(
        fig,
        "Where the late folded field sits on the P2 sphere mesh",
        "The maps show the three-row result at q = −1. Each triangle is colored by the volume integral in its adjoining tetrahedron.",
    )
    fig.subplots_adjust(left=0.065, right=0.975, top=0.73, bottom=0.26, wspace=0.34)
    for ax, plane in zip(axes[:2], (0, 16)):
        mask = np.isclose(faces[:, :, 1], plane, atol=1e-10, rtol=0)
        keep = mask.sum(axis=1) == 3
        vertices = faces[keep][mask[keep]].reshape(-1, 3, 3)[:, :, [0, 2]]
        polygons = PolyCollection(vertices, edgecolors="#d2d9de", linewidths=0.27, cmap="magma")
        polygons.set_array(10 * np.log10(np.maximum(values[keep], 1e-9)))
        polygons.set_clim(-75, 0)
        ax.add_collection(polygons)
        ax.set(
            xlim=(0, 16),
            ylim=(0, 16),
            xticks=range(0, 17, 4),
            yticks=range(0, 17, 4),
            xlabel="x (cells)",
            ylabel="z (cells)",
            aspect="equal",
        )
        ax.set_title(f"DG boundary at y = {plane} cells", loc="left")
        ax.grid(False)
    ax = axes[-1]
    for name, k, color, label in (
        ("none", -1, INK, "Whitney, q = −1"),
        ("spatial", -1, BLUE, "Rows only, q = −1"),
        ("three-row", -1, TEAL, "Three rows, q = −1"),
        ("three-row", 0, ORANGE, "Three rows, q = 0"),
    ):
        a = arrays[f"pec_{name}_{k}"]
        ax.semilogx(
            np.arange(1, len(a) + 1),
            100 * np.cumsum(np.sort(a)[::-1]) / a.sum(),
            color=color,
            label=label,
            ls="--" if name == "spatial" else "-",
        )
    ax.set_title("Cumulative share of squared E", loc="left")
    ax.set(
        xlim=(1, len(a)), ylim=(0, 105), xlabel="Tetrahedra in decreasing order", ylabel="Share (%)"
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.27),
        ncol=2,
        columnspacing=1.0,
        handlelength=1.5,
        fontsize=8.2,
    )
    cb = fig.colorbar(
        polygons, cax=fig.add_axes((0.14, 0.102, 0.39, 0.027)), orientation="horizontal"
    )
    cb.set_label("Fraction of the squared field in this bin (dB)")
    save(fig, dest, "stock_localization")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--batch", default="stock-fine")
    parser.add_argument("--reference", default="stock-controls")
    args = parser.parse_args()
    folder = args.root / args.batch
    summary, components = verify(folder, *load(folder), args.root / args.reference)
    expected = {(target, control) for target in ("pec", "ghost") for control in VARIANTS}
    if set(zip(summary.target, summary.control)) != expected or len(summary) != len(expected):
        raise ValueError("Missing stock fine measurement")
    args.dest.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.dest / "stock_fine.csv", index=False)
    components.to_csv(args.dest / "stock_harmonics.csv", index=False)
    plot(components, args.dest)
    spatial(folder, summary, args.dest)
    print(
        summary[
            [
                "target",
                "control",
                "volume_max_q",
                "volume_folded_fraction",
                "edge_max_q",
                "edge_folded_fraction",
                "direct_relative_L2",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
