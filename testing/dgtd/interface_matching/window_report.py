"""Audit the stock sphere's long record against independently stopped acquisitions."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .charts import COLORS, LABELS, heading, plt, save
from .duration_report import late_trace, receivers
from .finite_report import METHODS, load, table_of_runs
from .scatter_batch import label
from .scattering import ANGLE, Case, rms_error
from .window_sweep import cutoffs, design


def checked(folder, coarse_pml=None, direction=None):
    runs, fields = load(folder)
    factors = {v["case"]["record"] for v in runs.values()}
    if len(factors) != 1:
        raise ValueError("Mixed stock durations")
    (factor,) = factors
    expected = {
        label(case) + "-" + method
        for case in design(factor, coarse_pml)
        if direction is None or direction == case.direction
        for method in METHODS
    }
    if expected != runs.keys():
        raise ValueError(f"Missing pair in {folder}")
    return runs, fields, histories(folder, runs, fields, factor)


def histories(folder, runs, fields, factor):
    """Reconstruct the normalized angular response at each recorded cutoff."""
    signals = {}
    for key, info in runs.items():
        raw = folder / key / "prefixes.npz"
        if raw.name not in info["sha256"]:
            raise ValueError("Unverified history")
        with np.load(raw, allow_pickle=False) as x:
            history = dict(x)
        base = replace(Case(**info["case"]), record=1)
        times = cutoffs(factor, info["dt"], base.duration)
        np.testing.assert_array_equal(history["steps"], list(times))
        np.testing.assert_array_equal(history["factor"], list(times.values()))
        for name in ("incident", "rcs", "far"):
            y = history[name]
            if y.shape != (len(times), *fields[key][name].shape) or not np.isfinite(y).all():
                raise ValueError(f"Invalid {name} history")
            np.testing.assert_allclose(y[-1], fields[key][name], rtol=1e-12, atol=1e-25)
        source = np.sum(abs(history["incident"]) ** 2, axis=-1)
        if not ((source > 0) & (source >= source.max(axis=1, keepdims=True) * 1e-4)).all():
            raise ValueError("Invalid incident spectrum in NTFF history")
        derived = 4 * np.pi * np.sum(abs(history["far"]) ** 2, axis=-1) / source[:, :, None]
        np.testing.assert_allclose(history["rcs"], derived, rtol=2e-12, atol=1e-28)
        signals[key] = history
    return signals


def relative(a, b):
    err = np.linalg.norm(a - b) / np.linalg.norm(b)
    if not err < 1e-9:
        raise ArithmeticError(f"Incompatible NTFF histories, relative error {err}")
    return err


def compare(folder, data, records):
    """Independent short NTFF amplitudes, RCS and saved receiver samples."""
    runs, fields, histories = data
    rows = []
    for key, info in runs.items():
        case = Case(**info["case"])
        sample = histories[key]
        full = receivers(folder / key / "run.h5")
        for i, factor in enumerate(sample["factor"]):
            factors = (
                (1, 2, 4, 8, 16, 32)
                if case.stock
                else ((1, 4) if case.pml == 12 else (1, 2, 4, 8, 16))
            )
            if factor not in factors:
                continue
            unit = label(replace(case, record=int(factor))) + "-" + info["method"]
            source, other, f = records[unit]
            for k in ("mesh", "mesh_file_sha256", "method", "n", "fine_dt", "dt", "frequencies_hz"):
                if other[k] != info[k]:
                    raise ValueError(f"Changed {k} in {unit}")
            if other["steps"] != sample["steps"][i]:
                raise ValueError(f"Step count mismatch {unit}")
            for name in ("freq", "directions", "axes", "mie", "positions", "weights"):
                np.testing.assert_array_equal(fields[key][name], f[name])
            result = dict(
                batch=folder.name, reference=source.name, run=key, comparison=unit, factor=factor
            )
            for name in ("incident", "far", "rcs"):
                result[name + "_relative_L2"] = relative(sample[name][i], f[name])
            short = receivers(source / unit / "run.h5")
            result["rx_relative_L2"] = relative(full[:, : short.shape[1]], short)
            rows.append(result)
    return rows


def series(folder, data):
    runs, fields, histories = data
    rows, blocks, patterns = [], [], {}
    for key, info in runs.items():
        target = info["case"]["target"]
        method = info["method"]
        history = histories[key]
        field = fields[key]
        count = 2 * len(ANGLE)
        truth = field["mie"].reshape(len(field["freq"]), -1)
        primary = history["rcs"][:, :, :count]
        patterns[f"{target}_{method}"] = history["far"][:, :, :count]
        patterns[f"{target}_{method}_inc"] = history["incident"]
        patterns.update(mie=truth, angle=ANGLE, step=history["steps"], frequency=field["freq"])
        tail = late_trace(receivers(folder / key / "run.h5"), info["dt"], history["steps"][0])
        blocks.append(tail.assign(target=target, method=method))
        for i, n in enumerate(history["steps"]):
            controls = history["rcs"][i, :, count:] @ field["weights"] / (4 * np.pi)
            error = rms_error(primary[i], truth)
            deviation = np.linalg.norm(primary[i] - primary[-1], axis=1) / np.linalg.norm(
                truth, axis=1
            )
            for j, f in enumerate(field["freq"]):
                row = dict(
                    target=target,
                    method=method,
                    steps=n,
                    record=history["factor"][i],
                    window_ns=history["factor"][i]
                    * (1.6 if info["case"]["band"] == "stock" else 3.2),
                    frequency_hz=f,
                    total_m2=controls[j],
                    incident_power=np.linalg.norm(history["incident"][i, j]) ** 2,
                )
                if target == "pec":
                    row.update(error=error[j], pattern_change_to_last=deviation[j])
                rows.append(row)
    df = pd.DataFrame(rows)
    required = df.loc[df.target == "pec"].select_dtypes("number")
    if not np.isfinite(required).all().all():
        raise ArithmeticError("Invalid stock sweep")
    return df, pd.concat(blocks, ignore_index=True), patterns


def late_spectrum(values, dt, start=3.2e-9):
    """Sum all receiver spectra and retain 3.9–4.1 GHz on a fourfold denser grid."""
    from scipy.fft import rfft, rfftfreq

    first = int(np.ceil(start / dt))
    length = values.shape[1] - first
    if first < 1 or length < 4:
        raise ValueError("Incomplete time history for spectral estimate")
    peak = np.linalg.norm(values[:, :first], axis=0).max()
    if peak <= 0:
        raise ValueError("Zero reference amplitude")
    window = np.hanning(length)
    freq = rfftfreq(4 * length, dt)
    selected = (freq >= 3.9e9) & (freq <= 4.1e9)
    power = np.zeros(selected.sum())
    for i in range(0, len(values), 12):
        x = rfft(values[i : i + 12, first:] * window, n=4 * length, axis=1)
        power += np.sum(abs(x[:, selected]) ** 2, axis=0)
    spectrum = np.sqrt(power) / window.sum() / peak
    if not len(spectrum) or not np.isfinite(spectrum).all():
        raise ValueError("Missing late spectral data")
    return freq[selected], spectrum, 1 / (length * dt)


def long_checks(folder, data, dest):
    """Sensitivity to averaging the final cutoffs and to changes in the late field."""
    runs, fields, histories = data
    rows, lines, phases = [], [], []
    for key, info in runs.items():
        if info["case"]["target"] != "pec":
            continue
        method = info["method"]
        dt = info["dt"]
        history = histories[key]
        f = fields[key]
        x = receivers(folder / key / "run.h5")
        freq, magnitude, spacing = late_spectrum(x, dt)
        lines.append(
            pd.DataFrame(
                dict(
                    method=method, frequency_hz=freq, amplitude=magnitude, native_spacing_hz=spacing
                )
            )
        )
        count = 2 * len(ANGLE)
        theory = f["mie"].reshape(len(f["freq"]), count)
        i4 = np.flatnonzero(f["freq"] == 4e9).item()
        previous = {}
        for end in (32, 64, 128, 256):
            which = np.flatnonzero((history["factor"] >= end // 2) & (history["factor"] <= end))
            if not len(which) or not np.array_equal(
                history["factor"][which[[0, -1]]], [end // 2, end]
            ):
                raise ValueError("Missing stock cutoffs")
            far, incident = history["far"][which], history["incident"][which]
            for name, subset in (("rectangular", slice(-1, None)), ("mean", slice(None))):
                # Average complex transforms before converting to cross sections.
                field = far[subset, :, :count].mean(axis=0)
                drive = incident[subset].mean(axis=0)
                pattern = (
                    4
                    * np.pi
                    * np.sum(abs(field) ** 2, axis=-1)
                    / np.sum(abs(drive) ** 2, axis=-1)[:, None]
                )
                errors = rms_error(pattern, theory)
                if name == "rectangular":
                    np.testing.assert_allclose(
                        pattern, history["rcs"][which[-1], :, :count], rtol=2e-12, atol=1e-28
                    )
                tag = dict(method=method, window_ns=1.6 * end, taper=name)
                block = pd.DataFrame(
                    dict(frequency_hz=f["freq"], error=errors, count=len(which[subset]))
                )
                if name in previous:
                    block["pattern_change"] = np.linalg.norm(
                        pattern - previous[name], axis=1
                    ) / np.linalg.norm(theory, axis=1)
                rows.append(block.assign(**tag))
                previous[name] = pattern
            if end < 64:
                continue
            # Across each group of eight nominally equal time increments,
            # test the one-frequency description on the far-field DFT.
            delta = dt * np.diff(history["steps"][which])
            if len(delta) != 8 or np.ptp(delta) > 1.01 * dt or delta.min() <= 0:
                raise ValueError("Unequal intervals for the long-run phase check")
            increments = np.diff(far[:, i4], axis=0).reshape(len(delta), -1) / delta[:, None]
            a, b = increments[:-1], increments[1:]
            z = np.vdot(a, b) / np.vdot(a, a)
            phases.append(
                dict(
                    method=method,
                    start_ns=0.8 * end,
                    stop_ns=1.6 * end,
                    mean_interval_s=delta.mean(),
                    gain_re=z.real,
                    gain_im=z.imag,
                    effective_offset_hz=np.angle(z) / (2 * np.pi * delta.mean()),
                    relative_residual=np.linalg.norm(b - z * a) / np.linalg.norm(b),
                )
            )
    for name, values in (
        ("spectrum", pd.concat(lines)),
        ("phases", pd.DataFrame(phases)),
        ("sensitivity", pd.concat(rows)),
    ):
        data = values.select_dtypes("number")
        if not np.isfinite(data.drop(columns="pattern_change", errors="ignore")).all().all():
            raise ArithmeticError(f"Invalid stock {name}")
        if "pattern_change" in data:
            if (
                not data.pattern_change.isna().equals(data.window_ns == 51.2)
                or not np.isfinite(data.pattern_change.dropna()).all()
            ):
                raise ArithmeticError("Invalid pattern change")
        values.to_csv(dest / f"stock_late_{name}.csv", index=False)


def plot(df, tail, dest):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.7))
    fig.subplots_adjust(left=0.092, right=0.975, top=0.79, bottom=0.16, hspace=0.47, wspace=0.23)
    heading(
        fig,
        "Stock PEC sphere  ·  Long observation windows",
        "Same stock mesh and pulse at every cutoff. The two Mie cuts use linear cross section and the original frequency samples.",
    )
    top, bin4, field, empty = axes.ravel()
    views = [
        (top, "Stock band, 2–5 GHz", "Band RMS error (%)"),
        (bin4, "Single frequency, 4 GHz", "Relative Mie error (%)"),
        (field, "Electric field after the pulse", "Mean squared E (dB)"),
        (empty, "Empty control at 4 GHz", "Total cross section (m²)"),
    ]
    for method in METHODS:
        style = dict(color=COLORS[method], label=LABELS[method])
        d = df[df.method == method]
        study = d[d.target == "pec"]
        main = study.groupby("window_ns").error.apply(lambda x: np.linalg.norm(x) / np.sqrt(len(x)))
        top.plot(main.index, 100 * main, marker="o", ms=3, **style)
        case = study[study.frequency_hz == 4e9]
        bin4.plot(case.window_ns, case.error * 100, marker="o", ms=3, **style)
        ghost = d[(d.frequency_hz == 4e9) & (d.target == "ghost")]
        empty.semilogy(ghost.window_ns, ghost.total_m2, marker="o", ms=3, **style)
        series = tail[(tail.target == "pec") & (tail.method == method)]
        series = series.iloc[series.relative_power.argmax() :]
        field.plot(
            0.5e9 * (series.start_s + series.end_s),
            10 * np.log10(series.relative_power.clip(lower=1e-30)),
            lw=1,
            **style,
        )
    for ax, title, ylabel in views:
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        if ax is field:
            ax.set_xlabel("Time (ns)")
            ax.set_xlim(0, df.window_ns.max())
            continue
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Record length (ns)")
        ticks = np.geomspace(1.6, 409.6, 9)
        ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
        if ax is not empty:
            ax.set_ylim(bottom=0)
    fig.legend(
        *top.get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.03)
    )
    save(fig, dest, "stock_windows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--references", nargs="+", default=["spheres-gpu", "longer", "tails"])
    parser.add_argument("--checks", nargs="+", default=["windows-cpu", "windows-smoke"])
    parser.add_argument("--long", help="Long stock acquisition")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    records = {}
    for name in args.references:
        path = args.root / name
        info, fields = load(path)
        for key, r in info.items():
            if r["case"]["band"] == "stock" and r["method"] in METHODS:
                if key in records:
                    raise ValueError(f"Duplicate reference {key}")
                records[key] = (path, r, fields[key])
    checks = []
    for group in args.checks:
        folder = args.root / group
        checks.extend(compare(folder, checked(folder), records))
    if args.long:
        folder = args.root / args.long
        data = checked(folder)
        checks.extend(compare(folder, data, records))
        frame, tail, patterns = series(folder, data)
        if frame.record.max() >= 256:
            long_checks(folder, data, args.dest)
        table_of_runs(data[0]).to_csv(args.dest / "stock_window_runs.csv", index=False)
        frame.to_csv(args.dest / "stock_windows.csv", index=False)
        tail.to_csv(args.dest / "stock_window_tail.csv", index=False)
        np.savez_compressed(args.dest / "stock_window_patterns.npz", **patterns)
        plot(frame, tail, args.dest)
        q = frame[(frame.target == "pec") & (frame.frequency_hz == 4e9)]
        print(100 * q.pivot(index="window_ns", columns="method", values="error"))
    table = pd.DataFrame(checks)
    print(table.groupby("batch").max(numeric_only=True).to_string())
    table.to_csv(args.dest / "stock_window_checks.csv", index=False)


if __name__ == "__main__":
    main()
