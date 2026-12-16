"""Paired comparisons for the finite-box controls on the two frozen meshes."""

import argparse
import json
from pathlib import Path

import h5py
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from gprMax.dgtd.matching import clock_rows, exchange_weight
from .charts import BRICK, INK, TEAL, heading, plt, save
from .factorial import CONTROLS
from .finite_report import DIR, compare_backends, integrate, load, table_of_runs
from .scatter_batch import label
from .scattering import ANGLE, Case, rms_error

NAMES = {
    "temporal": "Reduced exchange",
    "spatial": "Fixed rows",
    "combined": "Fixed rows + exchange",
    "three-row": "Clock rule, dual volumes",
    "tensor": "Clock rule, tensor",
    "interior": "Clock rule, interiors",
}


def resolved(folder, info, name):
    """Independently check both the applied exchange and the mass profile."""
    rows, scale, assembly = CONTROLS[name]
    with h5py.File(folder / "run.h5") as h:
        dg = h["dgtd"]
        a = dg.attrs
        bound, dt = a["interface_bound_s2_inv"], a["host_dt"]
        actual = a["exchange_filter_s2"]
        np.testing.assert_allclose(actual, scale * exchange_weight(bound, dt), rtol=2e-14, atol=0)
        if name != "none":
            if a["interface_assembly"] != assembly:
                raise ValueError("Incorrect edge assembly")
            if rows is None:
                rows = clock_rows(a["interface_host_step"], info["n"], a["exchange_alpha"])
            storage = dg["yee_storage"]
            np.testing.assert_allclose(storage["rows"][:], rows, atol=5e-15, rtol=0)
            for field in ("E", "H"):
                mass, fraction = (storage[f"{field}_{key}"][:] for key in ("mass", "fraction"))
                changed = np.count_nonzero(mass != fraction)
                if (
                    len(np.unique(storage[f"{field}_ids"][:])) != len(mass)
                    or not np.all(np.isfinite(mass) & (mass > 0))
                    or changed != info["corrected_" + field.lower()]
                    or bool(changed) != (name not in ("sham", "temporal"))
                ):
                    raise ArithmeticError("Invalid exterior mass control")
        return dict(
            control=name,
            assembly=assembly,
            scale=scale,
            bound=bound,
            exchange_filter_s2=actual,
            weights=json.dumps(rows.tolist()),
        )


def relative(x, y):
    return np.linalg.norm(x - y) / np.linalg.norm(y)


def audit(folder, replica=None):
    records, data = replica if replica is not None else load(folder)
    jobs = json.loads((folder / "manifest.json").read_text())["jobs"]
    table = table_of_runs(records).set_index("run")
    resolved_rows, rows = {}, []
    for key, info in records.items():
        case = Case(**info["case"])
        name = jobs[key]["control"]
        if key != label(case) + "-" + name or not info["frozen_mesh"]:
            raise ValueError("Mislabeled case or regenerated mesh")
        ref = label(case) + "-none"
        resolved_rows[key] = resolved(folder / key, info, name)
        if name == "sham":
            for field in ("probes", "far"):
                difference = relative(data[key][field], data[ref][field])
                if not difference < 1e-11:
                    raise ArithmeticError(f"Failed dummy control {key} {field}")
                resolved_rows[key]["sham_" + field + "_error"] = difference
        if case.target != "pec":
            continue
        ghost = key.replace("-pec-", "-ghost-")
        base = ref.replace("-pec-", "-ghost-")
        for k in ("axes", "freq", "incident", "directions", "weights", "steps", "dt"):
            np.testing.assert_allclose(data[key][k], data[ghost][k], rtol=1e-11, atol=1e-24)
        leak, default_leak = integrate(data[ghost]), integrate(data[base])
        theory = data[key]["mie"]
        cuts = []
        for run in [key, ref]:
            cut = data[run]["rcs"][:, : 2 * len(ANGLE)].reshape(theory.shape)
            np.testing.assert_allclose(rms_error(cut, theory), records[run]["rms"], atol=1e-14)
            cuts.append(rms_error(cut.reshape(len(theory), -1), theory.reshape(len(theory), -1)))
        resolutions = 299792458 / (case.spacing * case.freq) if case.stock else (10, 8, 6)
        for i, cpw in enumerate(resolutions):
            rows.append(
                dict(
                    batch=folder.name,
                    direction=case.direction,
                    psi=case.psi,
                    order=case.order,
                    cpw=cpw,
                    frequency_hz=case.freq[i],
                    control=name,
                    rms=cuts[0][i],
                    Whitney_rms=cuts[1][i],
                    gain_pp=100 * (cuts[1][i] - cuts[0][i]),
                    empty_m2=leak[i],
                    Whitney_empty_m2=default_leak[i],
                    empty_gain_dB=10 * np.log10(default_leak[i] / leak[i]),
                    run=key,
                    empty_run=ghost,
                )
            )
    details = table.join(
        pd.DataFrame.from_dict(resolved_rows, orient="index"), validate="one_to_one"
    )
    return details.assign(batch=folder.name).reset_index(), pd.DataFrame(rows)


def chart(frame, dest):
    """Display both directions of change with consistent benefit signs."""
    frame = frame[frame.order == 2]
    keys = [(d, psi, n) for d in DIR for psi in (90, 0) for n in (10, 8, 6)]
    colors = LinearSegmentedColormap.from_list("gain", [BRICK, "white", TEAL])
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.7))
    heading(
        fig,
        "What changes the finite-box error?",
        "Positive values favor the control over Whitney. Each column uses the same incident field, clock and paired mesh.",
    )
    fig.subplots_adjust(top=0.785, left=0.183, right=0.975, bottom=0.105, hspace=0.62)
    for axis, (value, title) in zip(
        axes,
        (
            ("gain_pp", "PEC sphere  ·  reduction in relative RMS error (percentage points)"),
            ("empty_gain_dB", "Empty enclosure  ·  reduction in integrated scattered power (dB)"),
        ),
    ):
        table = frame.pivot(index="control", columns=["direction", "psi", "cpw"], values=value)
        y = table.reindex(index=list(NAMES), columns=keys).to_numpy()
        if not np.isfinite(y).all():
            raise ArithmeticError("Incomplete finite control matrix")
        span = max(1, np.quantile(abs(y), 0.98))
        axis.imshow(y, cmap=colors, vmin=-span, vmax=span, aspect="auto")
        axis.set_title(title, loc="left", pad=30)
        axis.grid(False)
        axis.set_xticks(range(len(keys)), [str(n) for _, _, n in keys])
        axis.set_yticks(range(len(NAMES)), NAMES.values())
        for (i, j), score in np.ndenumerate(y):
            axis.text(
                j,
                i,
                f"{score:.1f}" if abs(score) >= 0.05 else "0.0",
                ha="center",
                va="center",
                size=8,
                color="white" if abs(score) > 0.65 * span else INK,
            )
        for j in range(0, len(keys), 3):
            direction, psi, _ = keys[j]
            axis.text(
                j + 1,
                -0.8,
                f"{DIR[direction]}  {psi}°",
                ha="center",
                va="bottom",
                size=8.5,
                weight="bold",
            )
            if j:
                axis.axvline(j - 0.5, color="white", lw=2)
        axis.set_xlabel("Host cells per wavelength, grouped by incidence and polarization angle ψ")
    save(fig, dest, "finite_controls")


def stock_spectra(root, runs):
    """Sum per-channel periodograms with the same time window on all meshes."""
    from .duration_report import receivers

    values, inputs, grid = [], [], None
    for row in runs.itertuples():
        if row.band != "stock" or row.record != 8 or row.psi != 90 or row.direction != "axial":
            raise ValueError("Expected the 12.8 ns stock measurement")
        x = receivers(root / row.batch / row.run / "run.h5")
        # Use three quarters of the data after the early response, and center
        # the first Hann zero at the start of the 3.2–12.8 ns interval.
        start = int(np.ceil(3.2e-9 / row.dt))
        y = x[:, start:]
        window = np.hanning(y.shape[1])
        n = 8 * y.shape[1]
        freq = np.fft.rfftfreq(n, row.dt)
        if grid is None:
            grid = freq
        np.testing.assert_array_equal(grid, freq)
        # Direct evaluation of the Fourier sum for the specified DFT bin.
        # The complex result is preserved for all 450 probe channels.
        phase = np.exp(-2j * np.pi * 4e9 * row.dt * np.arange(start, x.shape[1]))
        signal = y @ (phase * window) / np.sum(window)
        power = np.sum(abs(np.fft.rfft(y * window, n=n, axis=1)) ** 2, axis=0)
        scale = np.max(np.linalg.norm(x[:, :start], axis=0))
        spectrum = np.sqrt(power) / np.sum(window) / scale
        values.append(spectrum)
        inputs.append(signal)
        if not scale > 0 or not np.isfinite(spectrum).all():
            raise ArithmeticError(f"Invalid spectral normalization for {row.run}")
    return grid, np.asarray(values), np.asarray(inputs)


def stock_chart(root, dest, runs, metrics):
    from .charts import ORANGE, BLUE, VIOLET, MUTED

    freq, spectra, samples = stock_spectra(root, runs)
    np.savez_compressed(
        dest / "stock_spectra.npz",
        frequencies_hz=freq,
        run=np.asarray(runs.run.tolist()),
        order=runs.order.to_numpy(),
        relative_amplitude=spectra,
        probe_4GHz=samples,
    )
    colors = {
        "none": INK,
        "three-row": TEAL,
        "temporal": ORANGE,
        "spatial": BLUE,
        "tensor": VIOLET,
        "interior": MUTED,
        "combined": BRICK,
    }
    names = {
        "none": "Whitney",
        "three-row": "Three rows",
        "temporal": "Time only",
        "spatial": "Rows only",
        "tensor": "Tensor",
        "interior": "Interior",
        "combined": "Fixed pair",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), sharey="row")
    heading(
        fig,
        "Stock sphere  ·  Sensitivity to storage and exchange",
        "Top    12.8 ns acquisition, both Mie cuts          Bottom    Hann window from 3.2 to 12.8 ns, 150 probes",
    )
    fig.subplots_adjust(left=0.08, right=0.975, top=0.79, bottom=0.155, hspace=0.44, wspace=0.10)
    band = (freq >= 1.4e9) & (freq <= 5.6e9)
    for col, order in enumerate((2, 3)):
        ax, lo = axes[:, col]
        ax.set_title(f"P{order} on the stock mesh", loc="left")
        sub = runs[(runs.target == "pec") & (runs.order == order)]
        for name in ("tensor", "interior", "spatial", "temporal", "combined", "none", "three-row"):
            if order == 3 and name not in ("none", "three-row"):
                continue
            (i,) = sub.index[sub.control == name]
            d = metrics[(metrics.order == order) & (metrics.control == name)].sort_values(
                "frequency_hz"
            )
            style = dict(
                color=colors[name],
                label=names[name],
                lw=1.7 if name in ("none", "three-row") else 1.25,
                ls="--" if name in ("spatial", "temporal") else "-",
            )
            ax.plot(d.frequency_hz / 1e9, d.rms * 100, marker="o", **style)
            lo.plot(freq[band] / 1e9, 20 * np.log10(np.maximum(spectra[i, band], 1e-15)), **style)
        ax.set(xticks=np.arange(2, 5.1, 0.5), xlabel="Frequency (GHz)")
        lo.set(xlim=(1.4, 5.6), xlabel="Frequency (GHz)")
    axes[0, 0].set_ylim(0, 105 * metrics.rms.max())
    axes[0, 0].set_ylabel("Relative Mie error (%)")
    axes[1, 0].set_ylabel("Amplitude / early peak (dB)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.53, 0.022),
        ncol=7,
    )
    save(fig, dest, "stock_controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--batches", nargs="+", default=["p2-controls", "p3-controls"])
    parser.add_argument("--cpu-pilot", help="First CPU pilot with the earlier interior control")
    parser.add_argument("--stock-replica", help="CUDA stock extension containing the same duration")
    parser.add_argument("--table-only", action="store_true")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    collection = []
    for group in args.batches:
        results = load(args.root / group)
        collection.append(audit(args.root / group, results))
        if group == "p2-controls" and args.cpu_pilot:
            pilot = load(args.root / args.cpu_pilot)
            compared = compare_backends(pilot, results, exclude=("interior",))
            compared.to_csv(args.dest / "control_backends.csv", index=False)
    runs, metrics = [pd.concat(parts, ignore_index=True) for parts in zip(*collection)]
    if metrics.duplicated(["direction", "psi", "cpw", "control", "order"]).any():
        raise ValueError("Repeated finite control")
    stock = set(runs.band) == {"stock"}
    if runs.band.nunique() != 1:
        raise ValueError("Report stock and coarse studies separately")
    if stock and args.stock_replica:
        if len(args.batches) != 2:
            raise ValueError("Expected the P2 and P3 stock batches")
        p2 = runs.loc[runs.order == 2, "batch"].unique()
        if len(p2) != 1:
            raise ValueError("Expected a single P2 stock batch")
        original = load(args.root / p2[0])
        replica = load(args.root / args.stock_replica)
        compared = compare_backends(
            original, replica, exclude=set(CONTROLS) - {"none", "three-row"}
        )
        if len(compared) != 4:
            raise ValueError("Expected stock sphere and ghost controls on both backends")
        compared.to_csv(args.dest / "stock_control_backends.csv", index=False)
    if not args.table_only:
        for target, subset in runs.groupby("target"):
            for field in ("mesh_file_sha256", "mesh_hash", "tets", "dt", "steps"):
                if subset[field].nunique() != 1:
                    raise ValueError(f"Different {field} across {target} controls")
        if runs.groupby(["target", "order"]).n.nunique().max() != 1:
            raise ValueError("Different substep counts within a control group")
        for order, expected in ((2, set(CONTROLS)), (3, {"none", "three-row"})):
            selected = metrics[metrics.order == order]
            if set(selected.control) != expected or len(selected) != (7 if stock else 18) * len(
                expected
            ):
                raise ValueError(f"Incomplete order {order} comparisons")
    prefix = "stock_" if stock else ""
    runs.to_csv(args.dest / (prefix + "control_runs.csv"), index=False)
    metrics.to_csv(args.dest / (prefix + "control_errors.csv"), index=False)
    if not args.table_only:
        if stock:
            stock_chart(args.root, args.dest, runs, metrics)
        else:
            chart(metrics, args.dest)
    print(metrics.groupby(["order", "control"]).gain_pp.agg(["count", "min", "median", "max"]))


if __name__ == "__main__":
    main()
