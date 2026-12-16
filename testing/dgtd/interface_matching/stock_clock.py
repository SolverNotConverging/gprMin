"""Test whether changing only the fine step moves the stock sphere's late spectrum."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.fft import rfft

from .charts import BLUE, LABELS, ORANGE, TEAL, VIOLET, heading, plt, save
from .duration_report import receivers
from .factorial import make_case
from .factorial_report import resolved
from .finite_report import METHODS, load
from .scatter_batch import label
from .scattering import ANGLE, rms_error
from .stock_fine import START, TONE, phases
from .stock_fine_report import analyze

COUNTS = {
    0.75: {"pec": 18, "ghost": 14},
    0.64: {"pec": 20, "ghost": 16},
    0.54: {"pec": 24, "ghost": 18},
    0.36: {"pec": 36, "ghost": 26},
}
PROBES = [1980, 886, 1983, 1997, 1417]


def prediction(dt, n, reference_n=18, frequency=TONE):
    """Hold a single Verlet oscillator's semi-discrete frequency fixed."""
    if not 0 < frequency * dt < 0.5 or min(n, reference_n) < 2:
        raise ValueError("Invalid host frequency or fine count")
    u = reference_n * np.sin(np.pi * (1 - frequency * dt) / reference_n)
    if u >= n:
        raise ValueError("This mode is outside the stable Verlet range")
    return (1 - n * np.arcsin(u / n) / np.pi) / dt


def spectrum(values, dt, n, *, fold):
    """Late field amplitude relative to peak early vector norm at the same probes.

    The stored real series gives |X(f-F)| = |X(F-f)|, with F the host rate.
    Repeating one taper value for each group of n samples keeps the same
    frequency grid and time window on both clocks.
    """
    steps, remainder = divmod(values.shape[1], n)
    first = int(np.ceil(START / dt))
    if remainder or steps <= first + 3 or (fold and n < 2):
        raise ValueError("Incomplete fine samples or missing late interval")
    idx = first * n
    peak = np.linalg.norm(values[:, :idx], axis=0).max()
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("No early field to normalize")
    taper = np.repeat(np.hanning(steps - first), n)
    length = 8 * (steps - first)
    frequency = np.fft.rfftfreq(length, dt)
    selected = np.flatnonzero((frequency >= 2e9) & (frequency <= 5.5e9))
    bins = length - selected if fold else selected
    power = np.zeros(len(selected))
    # Chunk the fine transform so that the largest FFT fits in host memory.
    for i in range(0, len(values), 8):
        x = rfft(values[i : i + 8, idx:] * taper, n=n * length, axis=1)
        power += np.sum(abs(x[:, bins]) ** 2, axis=0)
    amplitude = np.sqrt(power) / (peak * taper.sum())
    if not np.isfinite(amplitude).all() or not np.all(amplitude > 0):
        raise ArithmeticError("Invalid late spectrum")
    return frequency[selected], amplitude


def observed(f, values):
    """Maximum over the same broad interval for all meshes and methods."""
    band = np.flatnonzero((f >= 3.7e9) & (f <= 5.2e9))
    if not len(band):
        raise ValueError("Missing comparison interval")
    i = band[values[band].argmax()]
    return f[i], values[i]


def focus(data, dt, n):
    """Return mass-normalized E channels for the five fixed tetrahedra."""
    np.testing.assert_array_equal(data["probe_elements"], PROBES)
    raw = data["probe_fields"]
    steps = int(data["steps"])
    mass, det = data["mass"], data["determinant"][PROBES]
    if raw.shape != (steps * n, len(PROBES), len(mass), 3) or not np.isfinite(raw).all():
        raise ValueError("Invalid local history")
    # Directly demodulate at the signed frequency and check against the
    # independent all-element phase accumulation for q = -1.
    phase = phases(steps, dt, n, frequency=TONE - 1 / dt).ravel() / n
    check = phase @ raw.reshape(len(phase), -1)
    saved = data["electric"][-1, PROBES].ravel()
    np.testing.assert_allclose(check, saved, rtol=1e-8, atol=1e-12)
    weighted = np.linalg.cholesky(mass).T @ raw
    weighted *= np.sqrt(det)[None, :, None, None]
    return weighted.reshape(len(phase), -1).T


def read(root, dg, reference):
    folder = root / f"stock-fine-{dg}"
    records, fields = load(folder)
    grid = []
    expected = set()
    for target, n in COUNTS[dg].items():
        case = make_case(target, "axial", 90, 2, 8)
        for method in METHODS:
            key = label(case) + "-" + method
            expected.add(key)
            path = folder / key
            info, field = records[key], fields[key]
            if not info["frozen_mesh"] or info["n"] != n or info["backend"] != "cpu":
                raise ValueError(f"Wrong clock or mesh for {path}")
            original, initial = reference[key]
            for item in ("mesh", "mesh_file_sha256", "case", "dt", "steps", "method"):
                if info[item] != original[item]:
                    raise ValueError(f"Changed {item} in {path}")
            for item in ("freq", "incident", "directions", "mie", "positions", "weights"):
                np.testing.assert_array_equal(field[item], initial[item])
            if dg == 0.75:
                for item in ("probes", "far", "rcs"):
                    np.testing.assert_array_equal(field[item], initial[item])
            saved = resolved(path, info, method)
            dt = info["dt"]
            with h5py.File(path / "run.h5") as h:
                a = h["dgtd"].attrs
                smallest = min(a["edge_dt_limit"], a["element_dt_limit"])
                if a["courant"] != dg or 2 * np.ceil(dt / (2 * smallest)) != n:
                    raise ValueError(f"Unverified Courant factor or fine step in {path}")
            summary, _ = analyze(path, info, method, field)
            with np.load(path / "fine.npz", allow_pickle=False) as f:
                history = f["history"].T
                with np.load(root / "stock-fine" / key / "fine.npz") as old:
                    checks = old.files if dg == 0.75 else ("tets", "edges", "edge_ids")
                    for item in checks:
                        np.testing.assert_array_equal(f[item], old[item])
                if target == "pec":
                    local = focus(f, dt, n)
            rx = receivers(path / "run.h5")
            freq, fast = spectrum(history, dt, n, fold=True)
            host, slow = spectrum(rx, dt, 1, fold=False)
            np.testing.assert_array_equal(freq, host)
            pred = prediction(dt, n) if target == "pec" else np.nan
            fine_tone, fine_level = observed(freq, fast)
            ext_tone, ext_level = observed(freq, slow)
            summary.update(
                batch=folder.name,
                dg_courant=dg,
                method=method,
                mesh_hash=info["mesh"],
                bound=saved["bound"],
                exchange_filter_s2=saved["exchange_filter_s2"],
                weights=saved["weights"],
                step_s=info["loop_s"] / info["steps"],
                predicted_hz=pred,
                fine_peak_hz=fine_tone,
                fine_peak_amplitude=fine_level,
                receiver_peak_hz=ext_tone,
                receiver_peak_amplitude=ext_level,
            )
            tags = dict(batch=folder.name, dg_courant=dg, n=n, method=method, target=target)
            trace = pd.DataFrame(dict(frequency_hz=freq, fast_amplitude=fast, rx_amplitude=slow))
            count = 2 * len(ANGLE)
            rcs = field["rcs"]
            bins = pd.DataFrame(
                dict(
                    frequency_hz=field["freq"],
                    integrated_m2=rcs[:, count:] @ field["weights"] / (4 * np.pi),
                )
            )
            if target == "pec":
                check, focused = spectrum(local, dt, n, fold=True)
                np.testing.assert_array_equal(freq, check)
                peak, level = observed(freq, focused)
                summary.update(local_peak_hz=peak, local_peak_amplitude=level)
                trace["local_amplitude"] = focused
                errors = rms_error(rcs[:, :count], field["mie"].reshape(len(bins), count))
                bins["mie_rms"] = errors
                summary["band_rms"] = np.sqrt(np.mean(errors**2))
            grid.append((summary, trace.assign(**tags), bins.assign(**tags)))
            print(folder.name, target, n, method, "peaks (GHz)", fine_tone * 1e-9, ext_tone * 1e-9)
    if set(records) != expected:
        raise ValueError(f"Unexpected clock controls in {folder}")
    return grid


def plot(summary, spectra, bands, dest):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.8), sharex="row")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.79, bottom=0.15, wspace=0.13, hspace=0.45)
    heading(
        fig,
        "Stock PEC sphere  ·  Changing the fine step",
        "Same mesh and full host Courant. Triangles show the single-oscillator prediction from the original 4 GHz bin.",
    )
    for row, color in zip(
        summary.query("target == 'pec' and method == 'three-row'").itertuples(),
        (TEAL, ORANGE, BLUE, VIOLET),
        strict=True,
    ):
        subset = spectra[
            (spectra.target == "pec") & (spectra.n == row.n) & (spectra.method == row.method)
        ]
        for a, k in zip(axes[0], ("local_amplitude", "rx_amplitude")):
            a.plot(
                subset.frequency_hz * 1e-9,
                20 * np.log10(subset[k]),
                color=color,
                lw=1.3,
                label=f"n = {row.n}",
            )
            a.plot(
                row.predicted_hz / 1e9,
                0.96,
                marker="v",
                markersize=6,
                color=color,
                transform=a.get_xaxis_transform(),
            )
        for a, method in zip(axes[1], METHODS):
            data = bands[(bands.target == "pec") & (bands.n == row.n) & (bands.method == method)]
            a.plot(data.frequency_hz / 1e9, 100 * data.mie_rms, "o-", color=color)
    axes[0, 0].set_title("Three rows  ·  five tetrahedra at F − f", loc="left")
    axes[0, 1].set_title("Three rows  ·  exterior receivers at f", loc="left")
    axes[0, 0].set_ylabel("Amplitude / early peak (dB)")
    axes[1, 0].set_ylabel("Angular RMS error (%)")
    for a in axes[0]:
        a.margins(y=0.13)
    axes[0, 0].set_xlim(2, 5.5)
    for a in axes[1]:
        a.set_ylim(0, 107 * bands.mie_rms.max())
    for i, method in enumerate(METHODS):
        axes[1, i].set_title(LABELS[method] + "  ·  Mie comparison", loc="left")
        axes[0, i].set_xlabel("Folded frequency f (GHz)")
        axes[1, i].set_xlabel("DFT frequency (GHz)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.024),
    )
    save(fig, dest, "stock_clock")


def report(root, dest):
    data = []
    base, fields = load(root / "stock-fine")
    reference = {k: (base[k], fields[k]) for k in base}
    for dg in COUNTS:
        data.extend(read(root, dg, reference))
    rows, traces, bins = zip(*data)
    summary = pd.DataFrame(rows)
    spectra = pd.concat(traces, ignore_index=True)
    bands = pd.concat(bins, ignore_index=True)
    if summary.duplicated(["method", "target", "dg_courant"]).any() or len(summary) != 16:
        raise ValueError("Incomplete fine clock sweep")
    dest.mkdir(parents=True, exist_ok=True)
    summary.to_csv(dest / "stock_clock.csv", index=False)
    spectra.to_csv(dest / "stock_clock_spectra.csv", index=False)
    bands.to_csv(dest / "stock_clock_bands.csv", index=False)
    plot(summary, spectra, bands, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    report(args.root, args.dest)
