"""Audit actual cavity fields, energy records, spectral stability, and costs."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .cavities import CONFIG, inspect
from gprMax.dgtd.matching import clock_rows, exchange_weight
from .charts import COLORS, LABELS, MUTED, heading, plt, save
from .sweep import digest

CAVITIES = ("screen-a", "screen-b", "medium-a", "medium-b", "long-a", "long-b", "long-c")
MODES = ("none", "three-row")
PANELS = {
    "vacuum": "Vacuum",
    "loaded": "Dielectric",
    "pec": "PEC inclusion",
    "graded": "Graded vacuum",
}


def records(root, name):
    m = json.loads((root / name / "manifest.json").read_text())
    if m["status"] != "complete" or m["failed"] or m["completed"].keys() != m["jobs"].keys():
        raise RuntimeError(f"Missing or invalid jobs in {name}")
    return m


def cavity(root, name, restart=None):
    """Only accept a restart that reran precisely the unfinished commands."""
    if restart:
        m = json.loads((root / name / "manifest.json").read_text())
        replacement = records(root, restart)
        missing = m["jobs"].keys() - m["completed"].keys()
        if (
            m["failed"]
            or not missing
            or missing != replacement["jobs"].keys()
            or not m["completed"].keys() <= m["jobs"].keys()
            or m["device"] != replacement["device"]
        ):
            raise ValueError(f"Unpaired restart for {name}")
        for key in missing:
            old, new = m["jobs"][key], replacement["jobs"][key]
            command = old["command"].copy()
            command[command.index("--output") + 1] = str((root / restart / key).resolve())
            if command != new["command"] or (old["case"], old["profile"]) != (
                new["case"],
                new["profile"],
            ):
                raise ValueError(f"Changed cavity setup in {restart}/{key}")
        m["completed"].update(replacement["completed"])
    else:
        m = records(root, name)
        missing = set()
    rows = []
    for key, job in m["jobs"].items():
        info = m["completed"][key]
        batch = restart if key in missing else name
        folder = root / batch / key
        args = job["command"]
        params = [int(args[args.index("--" + flag) + 1]) for flag in ("steps", "interval")]
        method = job["profile"]
        measured = inspect(folder, *params, method)
        if info != measured:
            raise ValueError(f"Manifest no longer matches {folder}")
        stem = folder / "dgtd_subgrid_p2"
        meta = json.loads(stem.with_suffix(".json").read_text())
        case = job["case"]
        if (
            meta["box_cells"] != (4 if case in ("large", "aligned") else 2)
            or meta["dielectric_inclusion"] != (case == "loaded")
            or meta["pec_inclusion"] != (case == "pec")
            or meta["graded"] != (case == "graded")
            or meta["match_yee"] != (case == "aligned")
            or meta["seed"] != (20261215 if case == "random" else None)
            or meta["backend"] != ("CUDA" if "--gpu" in args else "OpenMP")
        ):
            raise ValueError(f"Incorrect cavity controls for {folder}")
        if (
            meta["interface_matching"] != method
            or meta["host_courant"] != 1
            or meta["time_integrator"] != args[args.index("--integrator") + 1]
        ):
            raise ValueError("Mislabeled cavity")
        baseline = m["completed"][job["case"] + "-none"]
        if any(info[k] != baseline[k] for k in ("mesh", "host_dt", "tets", "min_edge_m", "steps")):
            raise ValueError("Unpaired comparison")
        with h5py.File(stem.with_suffix(".h5")) as h:
            a = h["dgtd"].attrs
            if a["time_integrator"] != meta["time_integrator"]:
                raise ValueError("Time integrator changed")
            speed = 299792458 / meta["host_spacing_m"]
            t = speed * meta["host_dt_s"]
            bound = a["interface_bound_s2_inv"] / speed**2
            alpha = a["exchange_filter_s2"] * speed**2
            scale = 1 / 16 if method == "three-row" else 1
            np.testing.assert_allclose(
                alpha, scale * exchange_weight(bound, t), rtol=1e-11, atol=1e-14
            )
            if not (0 <= alpha * bound <= 1 + 1e-12 and np.isclose(t, 1 / np.sqrt(3))):
                raise ArithmeticError("Invalid clock or exchange contraction")
            if method == "three-row":
                np.testing.assert_allclose(
                    meta["rows"], clock_rows(t, info["n"], alpha), rtol=2e-12, atol=1e-14
                )
                np.testing.assert_allclose(
                    [t, t / info["n"], bound, alpha],
                    [
                        a["interface_host_step"],
                        a["interface_fine_step"],
                        a["interface_bound"],
                        a["exchange_alpha"],
                    ],
                    rtol=1e-10,
                    atol=1e-12,
                )
                if bound * alpha > 1 / 16 + 1e-12:
                    raise ArithmeticError("Excessive matched exchange")
        data = pd.read_csv(stem.with_suffix(".csv"))
        energy = data.modified_energy_J
        late = data.time_s >= data.time_s.iloc[-1] - 4e-9
        ref = (data.time_s >= 2e-9) & (data.time_s <= 6e-9)
        peak = (energy[late] / energy[ref].median() - 1).abs().max()
        if not np.isfinite(peak) or peak > 5e-10:
            raise ArithmeticError("Late energy drift")
        rows.append(
            dict(
                batch=batch,
                case=job["case"],
                method=method,
                integrator=meta["time_integrator"],
                seed=meta.get("seed"),
                **{k: v for k, v in info.items() if k != "sha256"},
                late_drift=peak,
                late_ratio=energy[late].median() / energy[ref].median(),
                strides=json.dumps(meta.get("stride_counts", {"1": info["tets"]}), sort_keys=True),
                T=t,
                h=t / info["n"],
                alpha=alpha,
                bound=bound,
                contraction=alpha * bound,
                rows=json.dumps(meta.get("rows", [])),
                **{k[1:] + "_sha256": v for k, v in info["sha256"].items()},
            )
        )
    return pd.DataFrame(rows)


def trace(root, row):
    stem = root / row.batch / f"{row.case}-{row.method}" / "dgtd_subgrid_p2"
    data = np.genfromtxt(stem.with_suffix(".csv"), delimiter=",", names=True)
    time = data["time_s"]
    early = (time >= 2e-9) & (time <= 6e-9)
    e = data["modified_energy_J"]
    ratio = e / np.median(e[early]) - 1
    with h5py.File(stem.with_suffix(".h5")) as h:
        rx = np.array([group[k][:] for group in h["rxs"].values() for k in ("Ex", "Ey", "Ez")])
    return data["step"], ratio, rx


def divergence(root, frame):
    """Keep all sampled broken divergence and interior normal-field jumps."""
    rows = []
    for row in frame.itertuples():
        stem = root / row.batch / f"{row.case}-{row.method}" / "dgtd_subgrid_p2"
        report = json.loads(stem.with_suffix(".json").read_text())
        records = report["divergence_samples"]
        interval = report["sample_interval"]
        expected = {interval, row.steps // (2 * interval) * interval, row.steps}
        if (
            set(map(int, records)) != expected
            or report["last_sample_step"] != row.steps
            or "peak_dg_element" in report
            or "peak_yee_index" in report
        ):
            raise ValueError(f"Missing check or unexpected growth in {stem}")
        for sample, pair in records.items():
            div, jump = pair["dg_broken_div_b"], pair["dg_normal_b_jump"]
            if not np.isfinite([div, jump]).all() or min(div, jump) < 0:
                raise ArithmeticError("Invalid divergence diagnostic")
            if int(sample) == row.steps:
                np.testing.assert_allclose([row.div_b, row.jump_b], [div, jump], rtol=1e-14)
            rows.append(
                dict(
                    batch=row.batch,
                    case=row.case,
                    method=row.method,
                    integrator=row.integrator,
                    backend=row.backend,
                    steps=row.steps,
                    sample=int(sample),
                    time_s=int(sample) * row.host_dt,
                    div_b=div,
                    jump_b=jump,
                )
            )
    return pd.DataFrame(rows)


def compare_backends(root, cases):
    rows = []
    cpu = cases[cases.backend == "OpenMP"]
    cuda = cases[cases.backend == "CUDA"]
    for row in cpu.itertuples():
        matches = cuda[
            (cuda.case == row.case)
            & (cuda.method == row.method)
            & (cuda.integrator == row.integrator)
            & (cuda.steps == row.steps)
        ]
        if len(matches) != 1:
            raise ValueError("Ambiguous CUDA control")
        other = next(matches.itertuples())
        if any(
            getattr(row, key) != getattr(other, key)
            for key in ("mesh", "dt", "n", "strides", "rows")
        ):
            raise ValueError("CPU and CUDA used different meshes, clocks or weights")
        i, x, rx = trace(root, row)
        j, y, ry = trace(root, other)
        np.testing.assert_array_equal(i, j)
        err = np.linalg.norm(rx - ry) / np.linalg.norm(rx)
        max_abs = abs(rx - ry).max()
        if not np.isfinite(err) or err > 1e-9:
            raise ArithmeticError(f"Receiver mismatch {row.case} {row.method} {err}")
        rows.append(
            dict(
                cpu=row.batch,
                cuda=other.batch,
                case=row.case,
                method=row.method,
                steps=row.steps,
                integrator=row.integrator,
                mesh=row.mesh,
                n=row.n,
                relative_L2=err,
                max_absolute=max_abs,
                max_drift_difference=abs(x - y).max(),
            )
        )
    return pd.DataFrame(rows)


def compare_durations(root, frame):
    """A longer record must reproduce the earlier fields and energy samples."""
    rows = []
    for (case, method), runs in frame.groupby(["case", "method"]):
        records = list(runs.sort_values("steps").itertuples())
        if len({row.steps for row in records}) != len(records):
            raise ValueError(f"Repeated step count for {case} {method}")
        if len(records) == 1:
            continue
        last = records[-1]
        full_i, full_drift, full_rx = trace(root, last)
        for row in records[:-1]:
            i, drift, rx = trace(root, row)
            np.testing.assert_array_equal(i, full_i[: len(i)])
            diff = rx - full_rx[:, : row.steps]
            error = np.linalg.norm(diff) / np.linalg.norm(rx)
            peak = abs(drift - full_drift[: len(i)]).max()
            if not (np.isfinite([error, peak]).all() and error < 1e-9 and peak < 1e-11):
                raise ArithmeticError(f"Different trajectories for {row.batch} and {last.batch}")
            rows.append(
                dict(
                    case=case,
                    method=method,
                    batch=row.batch,
                    reference=last.batch,
                    steps=row.steps,
                    reference_steps=last.steps,
                    relative_L2=error,
                    max_absolute=abs(diff).max(),
                    max_drift_difference=peak,
                )
            )
    return pd.DataFrame(rows)


def stability_plots(root, frame, dest):
    fig, axes = plt.subplots(
        4, 2, figsize=(11, 10), gridspec_kw={"width_ratios": [0.94, 1.1]}, sharex="col"
    )
    fig.subplots_adjust(left=0.085, right=0.97, top=0.825, bottom=0.11, hspace=0.32, wspace=0.22)
    heading(
        fig,
        "Closed cavities at full Courant",
        "The left panels show the modified invariant after excitation. The right panels use the final 16,384 receiver samples.",
    )
    spectra = []
    energies = []
    for row in frame.itertuples():
        method = row.method
        color = COLORS[method]
        step, change, rx = trace(root, row)
        length = min(16384, row.steps // 2)
        start = np.searchsorted(step * row.host_dt, 2e-9)
        errors = change[start:]
        steps = step[start:]
        # Min and max preserve single-sample excursions even in a reduced plot.
        lower = np.arange(0, len(steps), max(1, len(steps) // 240))
        boundaries = steps[lower]
        low = np.minimum.reduceat(errors, lower)
        high = np.maximum.reduceat(errors, lower)
        avg = np.add.reduceat(errors, lower) / np.diff(np.r_[lower, len(steps)])
        energies.append(
            pd.DataFrame(
                dict(
                    case=row.case,
                    method=method,
                    first_step=boundaries.astype(int),
                    min_relative=low,
                    mean_relative=avg,
                    max_relative=high,
                )
            )
        )
        late = rx[:, -length:]
        spectrum = np.linalg.norm(
            np.fft.rfft((late - late.mean(axis=1, keepdims=True)) * np.hanning(length)), axis=0
        )
        freq = np.fft.rfftfreq(length, row.host_dt)
        np.testing.assert_allclose(freq[spectrum.argmax()], row.peak_hz, atol=1e-6, rtol=0)
        spectra.append(
            pd.DataFrame(dict(case=row.case, method=method, frequency_hz=freq, amplitude=spectrum))
        )
        if row.case not in PANELS:
            continue
        i = list(PANELS).index(row.case)
        a, b = axes[i]
        a.fill_between(boundaries / 1e3, low * 1e15, high * 1e15, alpha=0.18, color=color, lw=0)
        a.plot(boundaries / 1e3, avg * 1e15, color=color, lw=1, label=LABELS[method])
        a.set_ylabel(PANELS[row.case], weight="bold")
        a.set_xlim(0, row.steps / 1e3)
        if i == 0:
            a.set_title("Relative drift, × 10⁻¹⁵", loc="left")
            b.set_title("Late field spectrum (dB)", loc="left")
        a.axhline(0, lw=0.6, color=MUTED)
        power = 20 * np.log10(np.maximum(spectrum / spectrum.max(), 1e-12))
        b.plot(freq / 1e9, power, color=color, lw=0.75, alpha=0.86)
        b.set_ylim(-65, 3)
        b.set_xlim(0, 25)
        b.set_yticks([0, -20, -40, -60])
        if i == 3:
            a.set_xlabel("Host steps (thousands)")
            b.set_xlabel("Frequency (GHz)")
    labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(*labels, loc="lower center", bbox_to_anchor=(0.52, 0.022), ncol=2)
    fig.text(
        0.075,
        0.867,
        "Bands span each time bin. Each spectrum uses its own peak and a Hann window over the last samples.",
        color=MUTED,
        size=9,
    )
    save(fig, dest, "stability")
    pd.concat(energies).to_csv(dest / "energy_bands.csv", index=False)
    pd.concat(spectra).to_csv(
        dest / "late_spectra.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


def costs(root, names, dest):
    samples = []
    for group in names:
        m = records(root, group)
        for key, job in m["jobs"].items():
            if "sampled_peak_mib" in job:
                raise ValueError("Do not use instrumented memory repeats as timings")
            data = m["completed"][key]
            folder = root / group / key
            if json.loads((folder / "timing.json").read_text()) != data:
                raise ValueError("Altered cost record")
            if digest(root / group / f"mesh-{job['cells']}.npz") != data["mesh_file_sha256"]:
                raise ValueError("Altered timing mesh")
            if not (np.isfinite(data["final_norm"]) and data["final_norm"] > 0):
                raise ArithmeticError("Invalid timed simulation")
            with h5py.File(folder / "timed.h5") as h:
                if (
                    h.attrs["Iterations"] != data["warmup"] + data["steps"]
                    or h["dgtd"].attrs["mesh_sha256"] != data["mesh"]
                ):
                    raise ValueError("Timing reached the wrong final step or mesh")
            if job["trial"]:
                if not data["frozen"]:
                    raise ValueError("Setup includes a mesher run")
                samples.append(dict(**data, batch=group, trial=job["trial"]))
    df = pd.DataFrame(samples)
    df.to_csv(dest / "timing_repeats.csv", index=False)
    reports = []
    for (batch, backend, cells), group in df.groupby(["batch", "backend", "cells"]):
        times = group.pivot(index="trial", columns="method", values="step_ms")
        if (
            len(times) < 3
            or times.isna().any().any()
            or group.mesh.nunique() != 1
            or group.n.nunique() != 1
        ):
            raise ValueError("Timing comparison needs at least three repeats and common steps")
        ratios = 100 * (times["three-row"] / times["none"] - 1)
        for method in MODES:
            part = group[group.method == method]
            np.testing.assert_allclose(part.final_norm, part.final_norm.iloc[0], rtol=1e-11)
            a = part.iloc[0]
            reports.append(
                dict(
                    batch=batch,
                    backend=backend,
                    cells=cells,
                    method=method,
                    mesh=a.mesh,
                    tets=a.tets,
                    corrected_e=a.corrected_e,
                    corrected_h=a.corrected_h,
                    n=a.n,
                    trials=len(part),
                    steps=a.steps,
                    warmup=a.warmup,
                    setup_s=part.setup_without_compiler_s.median(),
                    cuda_compiler_or_cache_s=part.cuda_compile_or_cache_s.median(),
                    post_s=part.post_s.median(),
                    median_ms=part.step_ms.median(),
                    low_ms=part.step_ms.min(),
                    high_ms=part.step_ms.max(),
                    overhead_pct=ratios.median() if method == "three-row" else 0,
                    low_pct=ratios.min() if method == "three-row" else 0,
                    high_pct=ratios.max() if method == "three-row" else 0,
                    peak_rss_mib=part.peak_rss_mib.max(),
                    private_lookup_bytes=a.extra_lookup_bytes,
                    device_resident_mib=part.device_resident_mib.max()
                    if backend == "CUDA"
                    else None,
                )
            )
    summary = pd.DataFrame(reports)
    summary.to_csv(dest / "cost.csv", index=False)
    return df, summary


def memory(root, group, summary, dest):
    """Validate per-process GPU readings independently of the timed trials."""
    m = records(root, group)
    entries = []
    for key, job in m["jobs"].items():
        info = m["completed"][key]
        folder = root / group
        if json.loads((folder / key / "timing.json").read_text()) != info:
            raise ValueError("Changed memory trial")
        if not job["trial"]:
            continue
        data = pd.read_csv(folder / f"{key}-memory.csv")
        live = data[data.resident_mib > 0]
        peak = max(live.resident_mib.max(), info["device_resident_mib"])
        if (
            len(data) != job["sample_count"]
            or len(live) < 3
            or not np.isfinite(data).all().all()
            or not data.elapsed_s.is_monotonic_increasing
            or live.resident_mib.max() != job["sampled_peak_mib"]
        ):
            raise ValueError(f"Missing GPU readings for {key}")
        row = summary[
            (summary.backend == "CUDA")
            & (summary.cells == info["cells"])
            & (summary.method == info["method"])
        ]
        if len(row) != 1 or not info["frozen"] or info["mesh"] != row.mesh.item():
            raise ValueError("Memory trial used a different mesh")
        entries.append(
            dict(
                trial=job["trial"],
                cells=job["cells"],
                method=job["method"],
                mesh=info["mesh"],
                live_samples=len(live),
                median_interval_ms=1000 * live.elapsed_s.diff().median(),
                max_interval_ms=1000 * live.elapsed_s.diff().max(),
                peak_rss_mib=info["peak_rss_mib"],
                sampled_peak_mib=peak,
            )
        )
    measured = pd.DataFrame(entries)
    counts = measured.groupby(["cells", "method"]).size()
    if len(counts) != 4 or counts.min() < 3:
        raise ValueError("Missing repeated GPU memory trials")
    measured.to_csv(dest / "device_memory.csv", index=False)


def cost_plot(df, dest):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.7))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.20, top=0.73, wspace=0.32)
    fig.text(0.06, 0.95, "Measured cost on identical meshes", size=15, weight="bold", va="top")
    fig.text(
        0.06,
        0.86,
        "Single-process repeats after warmup. Horizontal lines mark medians. Axes use different scales.",
        size=9.3,
        color=MUTED,
        va="top",
    )
    for ax, backend in zip(axes, ["CPU", "CUDA"]):
        runs = df[df.backend == backend]
        ax.set_title("OpenMP, one thread" if backend == "CPU" else "CUDA, TITAN RTX")
        ax.set_ylabel("Milliseconds per host step")
        for index, method in enumerate(MODES):
            center = 2 * index - 1
            for j, size in enumerate([2, 4]):
                d = runs[(runs.method == method) & (runs.cells == size)].step_ms
                x = j + 0.135 * center
                ax.scatter(
                    x + np.linspace(-0.045, 0.045, len(d)),
                    d,
                    color=COLORS[method],
                    s=27,
                    alpha=0.65,
                    label=LABELS[method] if j == 0 else None,
                )
                ax.plot([x - 0.10, x + 0.10], [d.median()] * 2, color=COLORS[method], lw=2.2)
        ax.set_xticks([0, 1], ["2 × 2 × 2", "4 × 4 × 4"])
        ax.set_xlabel("DG box in host cells")
        ax.set_xlim(-0.44, 1.44)
        ax.set_ylim(0, runs.step_ms.max() * 1.12)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.51, 0.013),
    )
    save(fig, dest, "cost")


def bounds(root, dest):
    b = pd.concat(
        [
            pd.read_csv(root / group / "bounds.csv")
            for group in (
                "bounds",
                "bounds-loaded",
                "bounds-pec",
                "bounds-graded",
                "bounds-aligned",
            )
        ]
    )
    assemblies = {"none", "dual", "interior", "tensor"}
    expected = {("vacuum", n, a) for a in assemblies for n in (2, 4)}
    expected |= {(m, 2, a) for m in ("graded", "loaded", "pec") for a in ("none", "dual")}
    expected |= {("aligned", 4, a) for a in ("none", "dual")}
    if (
        set(zip(b.material, b.box_cells, b.assembly)) != expected
        or len(b) != len(expected)
        or b.groupby(["material", "box_cells"]).mesh_hash.nunique().max() != 1
    ):
        raise ValueError("Missing or unpaired stability bounds")
    if not (
        (b.slow_squared < 4)
        & (b.fast_upper < 4)
        & (b.min_e > 0)
        & (b.min_h > 0)
        & (b.slow_residual < 1e-8)
        & (b.block_check < 1e-11)
        & (b.contract <= 1)
    ).all():
        raise ArithmeticError("Invalid assembled stability bound")
    b.to_csv(dest / "bounds.csv", index=False)
    spectral, multipliers = [], {}
    for order, cells, folder in ((2, 2, "multipliers"), (3, 4, "multipliers-p3")):
        part = pd.read_csv(root / folder / "amplification.csv")
        if (
            set(part.assembly) != assemblies
            or len(part) != len(assemblies)
            or set(part.order) != {order}
            or set(part.cells) != {cells}
            or part.mesh_hash.nunique() != 1
        ):
            raise ValueError("Incomplete amplification analysis")
        for row in part.itertuples():
            eig = np.load(root / folder / row.assembly / "multipliers.npy", allow_pickle=False)
            if (
                eig.shape != (row.size,)
                or not np.isfinite(eig).all()
                or abs(abs(eig) - 1).max() > 1e-10
                or row.outside
                or not row.superposition < 1e-12
            ):
                raise ArithmeticError("Invalid amplification factors")
            np.testing.assert_allclose(
                [row.radius, row.min_radius], [abs(eig).max(), abs(eig).min()], atol=3e-15, rtol=0
            )
            multipliers[f"p{order}_{row.assembly}"] = eig
        spectral.append(part)
    p = pd.concat(spectral, ignore_index=True)
    np.savez_compressed(dest / "multipliers.npz", **multipliers)
    work = pd.concat(
        [pd.read_csv(root / name / "amplification.csv") for name in ("work-p2", "work-p3")]
    )
    if len(work) != 2 * len(assemblies) or set(zip(work.order, work.assembly)) != {
        (o, a) for a in assemblies for o in (2, 3)
    }:
        raise ValueError("Incomplete work or reversibility study")
    if work[["reverse_64", "fast_work", "slow_work"]].abs().max().max() > 1e-11:
        raise ArithmeticError("Work or reversal check failed")
    ids = ["cells", "order", "assembly", "size", "mesh_hash", "n"]
    joined = work.merge(
        p[ids + ["radius", "min_radius", "outside", "superposition"]],
        on=ids,
        how="outer",
        validate="one_to_one",
    )
    if joined.isna().any().any():
        raise ValueError("Inconsistent time reversal and amplification operators")
    joined.to_csv(dest / "amplification.csv", index=False)
    return b


def check_operators(frame, assembled):
    """Tie each uniform-clock energy record to its own six-face operator."""
    for row in frame[frame.integrator == "verlet"].itertuples():
        material = "vacuum" if row.case in ("vacuum", "large", "random") else row.case
        width = 4 if row.case in ("large", "aligned") else 2
        method = "dual" if row.method == "three-row" else "none"
        match = assembled[
            (assembled.material == material)
            & (assembled.box_cells == width)
            & (assembled.assembly == method)
        ]
        if len(match) != 1 or match.mesh_hash.item() != row.mesh:
            raise ValueError(f"Wrong bound for {row.case}, {row.method}")
        bound = match.iloc[0]
        np.testing.assert_allclose(
            [
                bound.n,
                bound.tetrahedra,
                bound.corrected_e,
                bound.corrected_h,
                bound.host_dt,
                bound["dt"],
                bound.contract,
                bound.shared_upper,
            ],
            [
                row.n,
                row.tets,
                row.corrected_e,
                row.corrected_h,
                row.host_dt,
                row.dt,
                row.contraction,
                row.bound * row.h**2,
            ],
            rtol=1e-11,
            atol=0,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--batches", nargs="+", default=[*CAVITIES, "lts-gpu", "lts-screen", "cpu-screen"]
    )
    parser.add_argument("--timings", nargs="*", default=["cost-cpu-v2", "cost-gpu"])
    parser.add_argument(
        "--resume", nargs=2, action="append", default=[], metavar=("STOPPED", "RESTART")
    )
    parser.add_argument("--memory", help="Separate CUDA process-memory batch")
    parser.add_argument("--operator-root", type=Path, help="Directory of repeated operator checks")
    args = parser.parse_args()
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    assembled = bounds(args.operator_root or args.root, dest)
    if args.timings:
        timings, summary = costs(args.root, args.timings, dest)
        print(
            summary[["backend", "cells", "method", "median_ms", "overhead_pct"]].to_string(
                index=False
            )
        )
        cost_plot(timings, dest)
        if args.memory:
            memory(args.root, args.memory, summary, dest)
    restarts = dict(args.resume)
    if len(restarts) != len(args.resume) or not restarts.keys() <= set(args.batches):
        raise ValueError("Unknown or repeated cavity restart")
    frame = pd.concat(
        [cavity(args.root, name, restarts.get(name)) for name in args.batches], ignore_index=True
    )
    check_operators(frame, assembled)
    repeats = frame.groupby(["integrator", "case", "method"])
    for name in ("mesh", "T", "n", "alpha", "rows", "strides"):
        if repeats[name].nunique().max() != 1:
            raise ValueError(f"Different {name} across durations or backends")
    frame.to_csv(dest / "cavities.csv", index=False)
    divergence(args.root, frame).to_csv(dest / "divergence.csv", index=False)
    if "cpu-screen" in args.batches:
        baseline = args.root / "baseline-vacuum/dgtd_subgrid_p2.csv"
        replay = args.root / "cpu-screen/vacuum-none/dgtd_subgrid_p2.csv"
        if baseline.read_bytes() != replay.read_bytes():
            raise ValueError("Default CPU vacuum trajectory differs from pre-edit baseline")
    compared = compare_backends(args.root, frame)
    if len(compared):
        compared.to_csv(dest / "backend_comparison.csv", index=False)
    uniform = frame[(frame.integrator == "verlet") & (frame.backend == "CUDA")]
    for size, group in uniform.groupby("steps"):
        expected = {(case, method) for case in CONFIG for method in MODES}
        if set(zip(group.case, group.method)) != expected or len(group) != len(expected):
            raise ValueError(f"Missing paired cavities at {size}")
    prefixes = compare_durations(args.root, uniform)
    if not prefixes.empty:
        prefixes.to_csv(dest / "duration_comparison.csv", index=False)
    print(frame.groupby(["integrator", "backend", "steps"]).max_drift.agg(["count", "max"]))
    stability_plots(args.root, uniform[uniform.steps == uniform.steps.max()], dest)


if __name__ == "__main__":
    main()
