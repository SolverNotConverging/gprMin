"""Compare source-driven vacuum box fields to the unbroken Yee cavity."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .charts import COLORS, LABELS, MUTED, heading, plt, save
from .sweep import digest

CASES = {
    "vacuum": "Small",
    "graded": "Small, graded",
    "large": "Large",
    "aligned": "Large, aligned",
}


def read(stem, steps):
    meta = json.loads(stem.with_suffix(".json").read_text())
    if (
        meta["outcome"] != "completed"
        or meta["host_courant"] != 1
        or meta["source_frequency_hz"] != 8e9
        or meta["last_sample_step"] != steps
        or meta["dielectric_inclusion"]
        or meta["pec_inclusion"]
        or meta["seed"] is not None
    ):
        raise ValueError(f"Wrong vacuum reference in {stem}")
    with h5py.File(stem.with_suffix(".h5")) as f:
        for name, pos in [
            ("rxs/rx1", [5, 8, 10]),
            ("rxs/rx2", [14, 13, 11]),
            ("srcs/src1", [4, 6, 7]),
        ]:
            np.testing.assert_array_equal(f[name].attrs["GridPosition"], pos)
        dt = f.attrs["dt"]
        np.testing.assert_allclose(f.attrs["dx_dy_dz"], 0.003, rtol=1e-14, atol=0)
        np.testing.assert_array_equal(f.attrs["nx_ny_nz"], [20] * 3)
        if (
            f.attrs["Iterations"] != steps
            or dt != meta["host_dt_s"]
            or f["srcs/src1"].attrs["Polarisation"] != "z"
        ):
            raise ValueError(f"Inconsistent source or clock in {stem}")
        source = f["srcs/src1/excitation/samples"][:]
        rx = np.array([f[f"rxs/rx{i}/{k}"][:] for i in (1, 2) for k in ("Ex", "Ey", "Ez")])
        if not np.isfinite(source).all() or not np.isfinite(rx).all() or rx.shape != (6, steps):
            raise ValueError("Missing reference or nonfinite receivers")
    return dt, source, rx


def spectral_density(rx, count=16384):
    signal = rx[:, -count:]
    spectrum = np.fft.rfft((signal - signal.mean(axis=1, keepdims=True)) * np.hanning(count))
    power = (abs(spectrum) ** 2).sum(axis=0)
    return power / power.sum()


def report(root, dest):
    cases = pd.read_csv(dest / "cavities.csv")
    subset = cases[
        (cases.steps == 500000)
        & (cases.backend == "CUDA")
        & (cases.integrator == "verlet")
        & cases.case.isin(CASES)
    ]
    if len(subset) != 8 or subset.duplicated(["case", "method"]).any():
        raise ValueError("Incomplete vacuum controls")
    stem = root / "yee-cavity" / "yee"
    clock, source, ref = read(stem, 500000)
    sample = pd.read_csv(stem.with_suffix(".csv"))
    np.testing.assert_array_equal(sample.step, np.r_[1, np.arange(50, 500001, 50)])
    values = sample.modified_energy_J
    base = values[sample.time_s.between(2e-9, 6e-9)].median()
    drift = (values[sample.time_s >= 2e-9] / base - 1).abs().max()
    if not np.isfinite(values).all() or not drift < 1e-10:
        raise ArithmeticError("Uniform cavity invariant error")
    spectra = {("uniform", "Yee"): spectral_density(ref)}
    baseline = spectra["uniform", "Yee"]
    freq = np.fft.rfftfreq(16384, clock)
    rows = []

    for row in subset.itertuples():
        path = root / row.batch / f"{row.case}-{row.method}" / "dgtd_subgrid_p2"
        if digest(path.with_suffix(".h5")) != row.h5_sha256:
            raise ValueError("Cavity fields changed")
        dt, drive, rx = read(path, row.steps)
        if dt != clock:
            raise ValueError("Changed reference clock")
        np.testing.assert_array_equal(drive, source)
        residual = rx - ref
        power = spectral_density(rx)
        spectra[row.case, row.method] = power
        if freq[power.argmax()] != row.peak_hz:
            np.testing.assert_allclose(freq[power.argmax()], row.peak_hz, rtol=1e-14)
        # Report short-time differences before the phase has wrapped many
        # times. The lossless cavity has no scattering steady state.
        for ns in (1, 2, 6, 20):
            end = int(np.floor(1e-9 * ns / dt))
            rows.append(
                dict(
                    case=row.case,
                    method=row.method,
                    backend=row.backend,
                    until_ns=ns,
                    steps=end,
                    relative_E=np.linalg.norm(residual[:, :end]) / np.linalg.norm(ref[:, :end]),
                    peak_hz=row.peak_hz,
                    uniform_peak_hz=freq[baseline.argmax()],
                    uniform_drift=drift,
                    late_total_variation=0.5 * sum(abs(power - baseline)),
                )
            )
    result = pd.DataFrame(rows)
    if not np.isfinite(result.select_dtypes("number")).all().all():
        raise ArithmeticError("Nonfinite vacuum comparison")
    result.to_csv(dest / "vacuum_reference.csv", index=False)
    pd.DataFrame(dict(frequency_hz=freq, normalized_power=baseline)).to_csv(
        dest / "yee_spectrum.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print(result[result.until_ns == 2].to_string(index=False))
    chart(result, spectra, freq, dest)


def chart(result, spectra, freq, dest):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.1), sharex="col", sharey="col")
    heading(
        fig,
        "The empty cavity as a phase check",
        "Six exterior channels share the same source and probes. The right panels use the last 16,384 host steps.",
    )
    fig.subplots_adjust(left=0.10, right=0.96, top=0.79, bottom=0.17, wspace=0.22, hspace=0.28)
    for row, key in zip(axes, ("vacuum", "large")):
        a, b = row
        a.set_title(CASES[key] + " box  ·  cumulative error", loc="left")
        b.set_title(CASES[key] + " box  ·  late spectral lines", loc="left")
        a.set_ylabel("Field difference / reference (%)")
        b.set_ylabel("Fraction of spectral power (dB)")
        a.set_xscale("log")
        a.set_xticks([1, 2, 6, 20], labels=["1", "2", "6", "20"])
        for mode in ("Yee", "none", "three-row"):
            color = MUTED if mode == "Yee" else COLORS[mode]
            label = "Uniform Yee" if mode == "Yee" else LABELS[mode]
            if mode != "Yee":
                part = result[(result.case == key) & (result.method == mode)]
                a.plot(part.until_ns, 100 * part.relative_E, marker="o", color=color)
            x = spectra["uniform" if mode == "Yee" else key, mode]
            b.plot(
                freq * 1e-9, 10 * np.log10(np.maximum(x, 1e-15)), color=color, lw=0.9, label=label
            )
        b.set_xlim(7.0, 9.1)
        b.set_ylim(-56, -3)
    # Apply the shared limits once, after both sizes have contributed data.
    axes[0, 0].set_ylim(0, 108 * result.relative_E.max())
    axes[1, 0].set_xlabel("End of record (ns)")
    axes[1, 1].set_xlabel("Frequency (GHz)")
    fig.legend(
        *axes[0, 1].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.025),
    )
    save(fig, dest, "vacuum_reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    report(args.root, args.dest)
