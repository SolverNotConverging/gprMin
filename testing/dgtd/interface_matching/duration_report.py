"""Compare the same pulse with progressively longer NTFF acquisition windows."""

import argparse
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .charts import COLORS, LABELS, heading, plt, save
from .finite_report import METHODS, integrate, load
from .scatter_batch import label
from .scattering import Case, rms_error


def designs():
    yield "Stock axial", Case(target="pec", band="stock", half=8, pml=6), (1, 2, 4, 8, 16, 32)
    for direction in ("axial", "face"):
        yield f"Coarse {direction}", Case(target="pec", direction=direction), (1, 2, 4, 8, 16)


def receivers(path):
    with h5py.File(path) as h:
        values = np.stack(
            [h[f"rxs/rx{i}/{k}"][:] for i in range(1, 151) for k in ("Ex", "Ey", "Ez")]
        )
        if values.shape != (450, h.attrs["Iterations"]) or not np.isfinite(values).all():
            raise ArithmeticError(f"Incomplete receiver array in {path}")
    return values


def late_trace(x, dt, first, *, window=0.4e-9):
    """Mean square field per sample, relative to the strongest early block."""
    # Work in physical time so the half-spaced stock run gets twice as many
    # samples per block. Discard only a trailing incomplete block.
    count = int(np.floor((x.shape[-1] - 1) * dt / window + 1e-6))
    indices = np.rint(window / dt * np.arange(count + 1)).astype(int)
    if count < 4 or indices[-1] > x.shape[-1] or np.min(np.diff(indices)) <= 0:
        raise ValueError("Need a complete early record and resolved time blocks")
    energy = np.mean(x**2, axis=0)
    power = np.array([energy[i:j].mean() for i, j in zip(indices, indices[1:])])
    base = np.max(power[indices[1:] <= first])
    if not np.isfinite(base) or base <= 0 or np.any(power < 0):
        raise ArithmeticError("Cannot normalize receiver array")
    return pd.DataFrame(
        dict(
            start_s=indices[:-1] * dt,
            end_s=indices[1:] * dt,
            power=power,
            relative_power=power / base,
        )
    )


def late_peak(x, dt):
    """Peak of the summed periodograms over the final half of the acquisition."""
    last = x[:, x.shape[-1] // 2 :]
    weighted = last * np.hanning(last.shape[1])
    spectrum = np.sum(abs(np.fft.rfft(weighted, axis=1)) ** 2, axis=0)
    freq = np.fft.rfftfreq(last.shape[1], dt)
    return freq[np.argmax(spectrum)], freq[1], np.linalg.norm(last) / np.linalg.norm(x)


def examine(series, case, factors, method, measurements):
    keys = [label(replace(case, record=f)) + "-" + method for f in factors]
    first, early, _ = measurements[keys[0]]
    last, _, folder = measurements[keys[-1]]
    full = receivers(folder / "run.h5")
    trace = late_trace(full, last["dt"], first["steps"])
    trace = trace.assign(series=series, target=case.target, method=method)
    rows = []
    prior = None
    for key, factor in zip(keys, factors):
        info, fields, folder = measurements[key]
        if info["case"]["record"] != factor or info["steps"] != fields["steps"]:
            raise ValueError(f"Unexpected record length for {key}")
        for name in ("dt", "n", "fine_dt", "mesh", "mesh_file_sha256", "backend", "frequencies_hz"):
            if info.get(name) != first.get(name):
                raise ValueError(f"Different {name} in {key}")
        if abs(case.duration * factor / info["dt"] - (info["steps"] - 1)) > 1.01:
            raise ValueError(f"Unexpected observation time for {key}")
        for name in ("freq", "positions", "axes", "directions", "mie"):
            np.testing.assert_array_equal(fields[name], early[name])
        incident_change = np.linalg.norm(fields["incident"] - early["incident"])
        incident_change /= np.linalg.norm(early["incident"])
        sub = receivers(folder / "run.h5") if key != keys[-1] else full
        mismatch = np.linalg.norm(sub - full[:, : sub.shape[1]]) / np.linalg.norm(sub)
        if not mismatch < 1e-10:
            raise ValueError(f"Earlier field history changed for {key}: {mismatch}")
        peak, freq_step, ratio = late_peak(sub, info["dt"])
        sigma = integrate(fields)
        item = dict(
            series=series,
            run=key,
            target=case.target,
            method=method,
            record=factor,
            window_ns=case.duration * factor * 1e9,
            steps=info["steps"],
            dt=info["dt"],
            receiver_prefix_error=mismatch,
            incident_change=incident_change,
            late_peak_hz=peak,
            bin_width_hz=freq_step,
            late_relative_L2=ratio,
            mean_total_m2=np.mean(sigma),
        )
        if case.target == "pec":
            truth = fields["mie"].reshape(len(case.freq), -1)
            cuts = fields["rcs"][:, : truth.shape[1]]
            err = rms_error(cuts, truth)
            item.update(
                band_rms=np.linalg.norm(err) / np.sqrt(len(err)),
                max_rms=np.max(err),
                worst_frequency_hz=case.freq[np.argmax(err)],
            )
            if prior is not None:
                item["max_pattern_change"] = np.max(
                    np.linalg.norm(cuts - prior, axis=1) / np.linalg.norm(truth, axis=1)
                )
            prior = cuts
        rows.append(item)
    return rows, trace


def plot(frame, traces, dest):
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 7.2), sharey="row")
    heading(
        fig,
        "PEC sphere  ·  Dependence on the observation time",
        "Top    Equal-frequency RMS error over both cuts          Bottom    150 probes from the peak 0.4 ns block onward",
    )
    fig.subplots_adjust(left=0.078, right=0.982, top=0.79, bottom=0.15, hspace=0.48, wspace=0.12)
    for col, (title, _, _) in enumerate(designs()):
        ax, lower = axes[:, col]
        ax.set_title(title, loc="left")
        for method in METHODS:
            rows = frame[
                (frame.series == title) & (frame.method == method) & (frame.target == "pec")
            ].sort_values("window_ns")
            time = rows.window_ns
            ax.plot(
                time, 100 * rows.band_rms, color=COLORS[method], marker="o", label=LABELS[method]
            )
            tail = traces[
                (traces.series == title) & (traces.method == method) & (traces.target == "pec")
            ]
            tail = tail.iloc[tail.relative_power.argmax() :]
            lower.plot(
                0.5e9 * (tail.start_s + tail.end_s),
                10 * np.log10(tail.relative_power.clip(lower=1e-30)),
                color=COLORS[method],
                lw=1.3,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(time, [f"{x:g}" for x in time])
        ax.set_xlabel("Record length (ns)")
        lower.set(xlabel="Time (ns)", xlim=(0, time.max()))
    axes[0, 0].set_ylim(0, 105 * frame.band_rms.max())
    axes[1, 0].set_ylim(top=3)
    axes[0, 0].set_ylabel("Relative Mie error (%)")
    axes[1, 0].set_ylabel("Mean squared E (dB)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.52, 0.022),
        ncol=2,
    )
    save(fig, dest, "record_length")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--batches", nargs="+", default=["spheres-gpu", "longer", "tails"])
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    measurements = {}
    for batch in args.batches:
        folder = args.root / batch
        records, fields = load(folder)
        if measurements.keys() & records.keys():
            raise ValueError("Duplicate records across batches")
        for key, data in records.items():
            measurements[key] = (data, fields[key], folder / key)
    totals, blocks = [], []
    for title, case, factors in designs():
        for target in ("pec", "ghost"):
            for method in METHODS:
                values, trace = examine(
                    title, replace(case, target=target), factors, method, measurements
                )
                totals.extend(values)
                blocks.append(trace)
    frame = pd.DataFrame(totals)
    traces = pd.concat(blocks, ignore_index=True)
    if not np.isfinite(traces.select_dtypes("number")).all().all():
        raise ArithmeticError("Non-finite receiver trace")
    for _, group in frame.groupby(["series", "target", "method"]):
        required = group.dropna(axis=1, how="all").select_dtypes("number")
        if "max_pattern_change" in required:
            if not np.isfinite(required.max_pattern_change.iloc[1:]).all():
                raise ArithmeticError("Invalid pattern comparison")
            required = required.drop(columns=["max_pattern_change"])
        if not np.isfinite(required).all().all():
            raise ArithmeticError("Invalid duration comparison")
    frame.to_csv(args.dest / "record_length.csv", index=False)
    traces.to_csv(args.dest / "record_tail.csv", index=False)
    print("Maximum receiver discrepancy", frame.receiver_prefix_error.max())
    print(
        100
        * frame[frame.target == "pec"].pivot(
            index=["series", "window_ns"], columns="method", values="band_rms"
        )
    )
    plot(frame, traces, args.dest)


if __name__ == "__main__":
    main()
