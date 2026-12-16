"""Verify checkpoints, compute paired statistics and plot the actual strip markers."""

import argparse
import json
from pathlib import Path

from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from . import modal, strip
from .charts import (
    BLUE,
    BRICK,
    COLORS,
    INK,
    LABELS,
    MUTED,
    ORANGE,
    TEAL,
    heading,
    plt,
    save,
)
from .sweep import FROZEN, REPO, cases, digest, write_json

PLANAR = ("pilot", "angles", "holdout", "transfer")
CHECKS = ("regularizer", "resolution", "loss-eta", "loss-r5", "loss-r6")
CONTROLS = ("Whitney", "Temporal", "Spatial", "Combined")
KEY = ["case_id", "pol", "model"]
TESTS = [
    "complex_R_error",
    "drive_error",
    "moved_probes",
    "moved_boundary",
    "period_extension_error",
    "yee_floor",
    "fit_residual",
    "fit_condition",
    "balance_error",
]


def table(path):
    # Use round-trip conversion so aggregating does not discard the complex data.
    options = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
    return pd.read_csv(path, **options)


def batch(folder, *, pencil=False, checkpoint=False):
    m = json.loads((folder / "manifest.json").read_text())
    # A stopped batch can contribute only completed and verified pairs.
    # The caller checks that the union matches the entire planned design.
    partial = (
        checkpoint and (not pencil or m["double"]) and m["completed"].keys() < m["jobs"].keys()
    )
    if m["failed"] or (
        not partial and (m["status"] != "complete" or set(m["jobs"]) != set(m["completed"]))
    ):
        raise RuntimeError(f"Missing or invalid results in {folder}")
    if pencil and digest(Path(__file__).with_name("bloch_check.py")) != m["source"]:
        raise ValueError("Changed independent Bloch solver")
    for name, stamp in m.get("sources", {}).items():
        if digest(REPO / name) != stamp:
            raise ValueError(f"Frozen evaluation code changed {name}")
    frames = []
    for key, entry in m["completed"].items():
        csv, raw = folder / f"{key}.csv", folder / f"{key}.npz"
        if digest(csv) != entry["csv_sha256"] or digest(raw) != entry["raw_sha256"]:
            raise ValueError(f"Checksum mismatch {key}")
        df = table(csv)
        if len(df) != entry["rows"] or set(df.case_id) != {key} or df.isna().any().any():
            raise ValueError(f"Missing rows or fields in {key}")
        if not np.isfinite(df.select_dtypes(include="number")).all().all():
            raise ArithmeticError(f"Nonfinite measurements {key}")
        with np.load(raw, allow_pickle=False) as arrays:
            if not all(np.isfinite(arrays[k]).all() for k in arrays.files):
                raise ArithmeticError(f"Nonfinite fields in {key}")
            if pencil:
                if digest(Path(m["jobs"][key]["input"])) != entry["input_sha256"]:
                    raise ValueError("Bloch input changed")
                if (
                    m["double"]
                    and df[["double_r_error", "double_drive_error", "odd_max"]].max().max() > 1e-7
                ):
                    raise ArithmeticError("Two-period mismatch")
            else:
                verify(case=m["jobs"][key], frame=df, arrays=arrays)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def verify(case, frame, arrays):
    if not frame.valid.all() or frame.duplicated(["calculation", "model", "pol"]).any():
        raise ValueError("Invalid or repeated scattering records")
    for key, value in case.items():
        if key in ("case_id", "series"):
            assert set(frame[key]) == {value}
        else:
            np.testing.assert_allclose(frame[key], float(value), atol=1e-13, rtol=0)
    models = set(CONTROLS)
    if float(case["theta_deg"]) in (0, 45):
        models.add("One row")
    if float(case["host_courant_factor"]) != 1 or (
        int(case["dg_order"]),
        int(case["fine_cubes_per_host"]),
    ) != (3, 4):
        models.add("Clock rule")
    if len(frame) != 4 * len(models) or set(frame.model) != models:
        raise ValueError(f"Missing controls in {case}")
    np.testing.assert_allclose(frame["T"], frame.host_courant_factor / np.sqrt(3), rtol=2e-14)
    np.testing.assert_allclose(frame.h * frame.n, frame["T"], rtol=2e-14)
    for row in frame.itertuples():
        prefix = f"{row.calculation}_{row.model}"
        j = ("TM", "TE").index(row.pol)
        power = arrays[prefix + "_power"][:, j]
        reflection = arrays[prefix + "_R"][:, j]
        if len(power) != row.n or power.min() < -2e-7 or row.n % 2:
            raise ArithmeticError(f"Clock or power mask error {case}")
        np.testing.assert_allclose(
            reflection[[j, 1 - j]],
            [complex(row.co_re, row.co_im), complex(row.cross_re, row.cross_im)],
            atol=1e-15,
            rtol=0,
        )
        amplitude = arrays[prefix + "_spectrum"][0, j, j]
        np.testing.assert_allclose(amplitude, complex(row.drive_re, row.drive_im), atol=2e-14)
        p = (abs(reflection) ** 2).sum()
        np.testing.assert_allclose(
            [row.power, row.total_dB, row.P0, row.P_other, row.balance_error],
            [p, 10 * np.log10(p), power[0], sum(power[1:]), 1 - p - power.sum()],
            atol=3e-14,
            rtol=2e-14,
        )


def anchor(frame):
    old = table(FROZEN / "joint_reflection.csv")
    old = old[
        (old["set"] == "original")
        & (old.p == 3)
        & (old.N == 6)
        & (old.theta == 45)
        & (old.phi == 0)
    ]
    new = frame[(frame.case_id == "Y005") & (frame.calculation == "half-space")]
    errors = []
    for pol in ("TM", "TE"):
        for previous, model in (
            ("Whitney", "Whitney"),
            ("Clock only", "Temporal"),
            ("smaller_diagonal", "Combined"),
        ):
            a = old[(old.pol == pol) & (old.model == previous)].iloc[0]
            b = new[(new.pol == pol) & (new.model == model)].iloc[0]
            errors.append(
                dict(
                    pol=pol,
                    model=model,
                    archived=previous,
                    co_error=abs(complex(a.re, a.im) - complex(b.co_re, b.co_im)),
                    drive_error=abs(
                        complex(a.drive0_re, a.drive0_im) - complex(b.drive_re, b.drive_im)
                    ),
                    P0_error=abs(a.P0 - b.P0),
                    P_other_error=abs(a.P_other - b.P_other),
                )
            )
    summary = pd.DataFrame(errors)
    if summary.filter(regex="_error$").max().max() > 1e-10:
        raise ArithmeticError("Y005 differs from the frozen joint calculation")
    return summary


def selected(frame):
    main = frame[frame.calculation == "half-space"].copy()
    adapted = main.series.isin(["mesh", "clock"])
    return main[
        ((~adapted) & (main.model == "Combined")) | (adapted & (main.model == "Clock rule"))
    ]


def summarize(data):
    study = data[data.series.isin(["pilot", "angle"])]
    graze = data[data.series == "grazing"]
    parts = {
        "development": study,
        "holdout": data[data.series == "holdout"],
        "grazing, propagating": graze[graze.fundamental_propagates],
        "grazing, cutoff": graze[~graze.fundamental_propagates],
        "shorter host step": data[data.series == "clock"],
        "order or mesh": data[data.series == "mesh"],
        "stress": data[data.series == "stress"],
    }
    rows = []
    for group, d in parts.items():
        if d.empty:
            continue
        for pol in ("TE", "TM", "pooled"):
            pop = d[d.pol == pol] if pol != "pooled" else d[(d.theta_deg != 0) | (d.pol == "TE")]
            worst = pop.loc[pop.gain_dB.idxmin()]
            peak = pop.loc[pop.total_dB.idxmax()]
            rows.append(
                dict(
                    group=group,
                    pol=pol,
                    planned=len(pop),
                    valid=int(pop.valid.sum()),
                    improved=int((pop.gain_dB > 0).sum()),
                    median_gain_dB=pop.gain_dB.median(),
                    min_gain_dB=worst.gain_dB,
                    weakest_case=worst.case_id,
                    weakest_pol=worst.pol,
                    worst_return_dB=peak.total_dB,
                    worst_case=peak.case_id,
                    worst_pol=peak.pol,
                    max_P0_loss_pp=max(0, -pop.P0_gain_pp.min()),
                    improved_P0=int((pop.P0_gain_pp > 0).sum()),
                    max_balance_error=pop.balance_error.abs().max(),
                )
            )
    return pd.DataFrame(rows)


def mechanism(frame, root):
    # Compute the supplemental one-row control at the weakest high angle.
    chosen = frame[
        (frame.calculation == "half-space")
        & (
            ((frame.case_id == "Y005") & (frame.pol == "TE"))
            | ((frame.case_id == "Y136") & (frame.pol == "TM"))
        )
    ]
    wave = modal.Wave(cases()[135])
    name, rows, _, (n, alpha, _) = next(v for v in modal.variants(wave, True) if v[0] == "One row")
    with np.load(root / "angles/Y136.npz") as raw:
        g, l = raw[f"G_{n}"], raw[f"L_{n}"]
        r, s = modal.response(wave, rows, alpha, g, l)
        port, samples = strip.fine_period(wave, rows, alpha, g, l)
        sr, ss, _, _ = strip.measure(wave, rows, port, samples)
        np.testing.assert_allclose(r, sr, atol=1e-11, rtol=0)
        np.testing.assert_allclose(s, ss, atol=1e-11, rtol=0)
        p = modal.power(wave, g, s)[:, 0]
    adm = wave.target[0] * (1 - r[0, 0]) / (1 + r[0, 0])
    extra = dict(
        case_id="Y136",
        model=name,
        pol="TM",
        target=wave.target[0],
        Y_re=adm.real,
        Y_im=adm.imag,
        co_re=r[0, 0].real,
        co_im=r[0, 0].imag,
        cross_re=r[1, 0].real,
        cross_im=r[1, 0].imag,
        total_dB=10 * np.log10(sum(abs(r[:, 0]) ** 2)),
        drive_phase=np.angle(s[0, 0, 0], deg=True),
        P0=p[0],
        P_other=sum(p[1:]),
    )
    return pd.concat([chosen[list(extra)], pd.DataFrame([extra])], ignore_index=True)


def angle_plot(frame, dest, sensitivity=False):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.16, top=0.79, wspace=0.10, hspace=0.14)
    title = "Oblique reflection at one Yee–DGTD interface"
    note = "P3, four fine cells per Yee edge, full Courant, zero azimuth. Curves give half-space power and circles show strip fits."
    if sensitivity:
        title = "Reflection gain depends on azimuth"
        note = "Positive gain means lower total reflected power with both changes. Each point uses the numerical phase angle in Yee."
    heading(fig, title, note, 0.07)
    d = frame[frame.series.isin(["pilot", "angle"])]
    for i, pol in enumerate(("TE", "TM")):
        for j, n in enumerate((10, 8, 6)):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(f"{n} cells per wavelength")
            if j == 0:
                ax.set_ylabel(
                    f"{pol}   " + ("Gain (dB)" if sensitivity else "Reflected power (dB)")
                )
            subset = d[(d.host_cpw == n) & (d.pol == pol)]
            if sensitivity:
                main = subset[(subset.calculation == "half-space") & (subset.model == "Combined")]
                ax.axhline(0, color=INK, lw=0.8)
                for angle, color, marker in ((0, BLUE, "o"), (22.5, ORANGE, "s"), (45, TEAL, "^")):
                    rows = main[(main.phi_deg == angle) | (main.theta_deg == 0)].sort_values(
                        "theta_deg"
                    )
                    assert len(rows) == 16
                    ax.plot(
                        rows.theta_deg,
                        rows.gain_dB,
                        marker=marker,
                        color=color,
                        lw=1.5,
                        ms=3.3,
                        label=f"{angle:g}° azimuth",
                    )
                ax.set_ylim(-2, 50)
            else:
                for model, style in zip(CONTROLS, ("-", "--", "-.", "-")):
                    pair = subset[(subset.phi_deg == 0) & (subset.model == model)].sort_values(
                        "theta_deg"
                    )
                    line = pair[pair.calculation == "half-space"]
                    points = pair[pair.calculation == "periodic strip"]
                    assert len(line) == len(points) == 16
                    color = COLORS[model]
                    ax.plot(
                        line.theta_deg,
                        line.total_dB,
                        color=color,
                        ls=style,
                        label=LABELS[model],
                        lw=2.0 if model == "Combined" else 1.45,
                    )
                    ax.plot(
                        points.theta_deg,
                        points.total_dB,
                        "o",
                        color=color,
                        ms=3,
                        mfc="white",
                        mew=0.8,
                    )
                ax.set_ylim(-82, 1)
                ax.set_yticks(range(-80, 1, 10))
            ax.set_xlim(-1, 76)
            ax.set_xticks(range(0, 76, 15))
    fig.text(0.53, 0.091, "Incidence from the interface normal (degrees)", ha="center")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if not sensitivity:
        handles.append(Line2D([], [], marker="o", mfc="white", color=INK, ls="none"))
        labels.append("Periodic strip")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.52, 0.015))
    save(fig, dest, "azimuth" if sensitivity else "reflection")


def mechanism_plot(data, dest):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.9), gridspec_kw={"width_ratios": [1.12, 1, 1]})
    heading(
        fig,
        "A smaller mismatch can still shift phase or excite other frequencies",
        "Six cells per wavelength, zero azimuth. The cross marks the centered Yee target. Bar lengths use the local axis scale.",
    )
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.12, top=0.765, hspace=0.64, wspace=0.48)
    models = ["Whitney", "One row", "Temporal", "Spatial", "Combined"]
    labels = [LABELS[m] for m in models]
    colors = [COLORS[m] for m in models]
    for row, (case, title) in enumerate(
        [("Y005", "Y005   ·   45° TE"), ("Y136", "Y136   ·   75° TM")]
    ):
        part = data[data.case_id == case].set_index("model").loc[models]
        ax = axes[row, 0]
        target = part.target.iloc[0]
        ax.set_title(title + "   /   admittance", loc="left", fontsize=10)
        ax.axhline(0, color=MUTED, lw=0.7)
        ax.axvline(target, color=MUTED, lw=0.7)
        ax.plot(target, 0, "x", color=INK, ms=10, mew=1.5, zorder=4)
        for i, m in enumerate(models):
            line = part.loc[m]
            ax.plot([target, line.Y_re], [0, line.Y_im], color=colors[i], lw=0.9, alpha=0.65)
            ax.plot(
                line.Y_re,
                line.Y_im,
                marker="os^Dv"[i],
                color=colors[i],
                ms=6,
                ls="none",
                label=labels[i],
            )
        if row:
            ax.set_ylim(-1.15, 0.45)
            ax.set_xlim(target - 0.38, 8.52)
        else:
            ax.set_ylim(-0.014, 0.056)
            ax.set_xlim(0.628, 0.705)
        ax.set_ylabel("Imaginary part")
        ax.set_xlabel("Real part")
        for idx, (col, text) in enumerate(
            [("drive_phase", "Principal drive phase (°)"), ("P_other", "Folded power (%)")], 1
        ):
            ax = axes[row, idx]
            ax.set_title(text, loc="left", fontsize=10)
            val = part[col].to_numpy() * (100 if idx == 2 else 1)
            span = np.ptp(np.r_[0, val])
            ax.set_xlim(
                min(0, min(val)) - 0.41 * span if min(val) < 0 else 0,
                max(0, max(val)) + 0.28 * span,
            )
            bars = ax.barh(labels, val, color=colors, height=0.55)
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=8)
            ax.invert_yaxis()
            ax.axvline(0, lw=0.75, color=INK)
            ax.grid(axis="y", visible=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 0.012))
    save(fig, dest, "mechanism")


def robustness_plot(data, dest):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.6), gridspec_kw=dict(width_ratios=(1, 1, 1.06)))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.735, bottom=0.19, wspace=0.27)
    fig.text(0.065, 0.95, "Where the reflection gain holds", size=15, weight="bold", va="top")
    fig.text(
        0.065,
        0.862,
        "Positive values favor matching. Hollow grazing markers indicate cutoff of the physical DG branch.",
        size=9.5,
        color=MUTED,
        va="top",
    )
    for j, (series, title, field, label) in enumerate(
        [
            ("holdout", "Held-out directions", "theta_deg", "Incidence (degrees)"),
            ("grazing", "Grazing incidence", "theta_deg", "Incidence (degrees)"),
            ("clock", "Shorter host steps", "host_courant_factor", "Host Courant factor"),
        ]
    ):
        ax = axes[j]
        d = data[data.series == series]
        ax.set_title(title, loc="left")
        ax.set_xlabel(label)
        ax.axhline(0, lw=0.85, color=INK)
        if j == 0:
            ax.set_ylabel("Gain in total reflected power (dB)")
        if j == 1:
            ax.set_xticks([76, 78, 80, 82])
        if j == 2:
            ax.set_xticks([0.5, 0.75, 0.9])
            ax.set_xlim(0.43, 0.965)
        for pol, color, marker in (("TE", TEAL, "o"), ("TM", BLUE, "^")):
            p = d[d.pol == pol]
            for ok in [True, False]:
                g = p[p.fundamental_propagates == ok]
                if not len(g):
                    continue
                ax.scatter(
                    g[field],
                    g.gain_dB,
                    marker=marker,
                    facecolors=color if ok else "white",
                    s=27,
                    edgecolors=color,
                    linewidth=0.95,
                    alpha=0.83,
                    label=pol if ok else None,
                )
        if j == 0:
            ax.legend(loc="lower left")
        if j == 2:
            loss = d.loc[d.gain_dB.idxmin()]
            ax.annotate(
                f"{loss.case_id} {loss.pol}   {loss.gain_dB:.1f} dB",
                (loss[field], loss.gain_dB),
                xytext=(13, 3),
                textcoords="offset points",
                color=BRICK,
                size=8,
                weight="bold",
            )
            ax.set_ylim(bottom=min(-30, loss.gain_dB - 5))
    save(fig, dest, "limits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--double", nargs="+", default=["double-pilot", "double-all"])
    parser.add_argument(
        "--checkpoints", nargs="*", default=[], help="Interrupted double-period batches"
    )
    args = parser.parse_args()
    root, dest = args.root, args.dest
    dest.mkdir(parents=True, exist_ok=True)
    frame = pd.concat([batch(root / n) for n in PLANAR], ignore_index=True).sort_values(
        KEY + ["calculation"]
    )
    all_ids = {c["case_id"] for c in cases()} | {"S001", "S002"}
    if set(frame.case_id) != all_ids or frame.duplicated(KEY + ["calculation"]).any():
        raise ValueError("Incomplete or duplicated plan")
    anchor(frame).to_csv(dest / "anchor.csv", index=False)
    flux = batch(root / "fundamental", pencil=True)
    if set(flux.case_id) != all_ids:
        raise ValueError("Incomplete fundamental analysis")
    np.testing.assert_allclose(
        frame[frame.calculation == "half-space"].sort_values(KEY).P0,
        flux.sort_values(KEY).P0,
        atol=2e-14,
        rtol=0,
    )
    pieces = [batch(root / name, pencil=True) for name in args.double]
    pieces.extend(batch(root / name, pencil=True, checkpoint=True) for name in args.checkpoints)
    double = pd.concat(pieces, ignore_index=True)
    if (
        not double.double.all()
        or double.duplicated(KEY).any()
        or not double.sort_values(KEY)[KEY + ["n"]]
        .reset_index(drop=True)
        .equals(flux.sort_values(KEY)[KEY + ["n"]].reset_index(drop=True))
    ):
        raise ValueError("Incomplete independent double period")
    double.sort_values(KEY).to_csv(
        dest / "double_period.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    frame = frame.merge(
        flux[KEY + ["min_overlap", "kx", "P_sector", "P_main", "P_parasitic", "closure"]],
        how="left",
        on=KEY,
        validate="many_to_one",
    )
    frame.to_csv(dest / "planar.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    primary = selected(frame).copy()
    whitney = frame[(frame.calculation == "half-space") & (frame.model == "Whitney")]
    columns = ["case_id", "pol", "total_dB", "P0", "P_main", "P_other"]
    primary = primary.merge(
        whitney[columns], on=["case_id", "pol"], suffixes=("", "_Whitney"), validate="one_to_one"
    )
    if len(primary) != 2 * len(all_ids) or primary.isna().any().any():
        raise ValueError("Incomplete paired comparisons")
    np.testing.assert_allclose(
        primary.gain_dB, primary.total_dB_Whitney - primary.total_dB, atol=1e-13, rtol=0
    )
    primary["P_main_gain_pp"] = 100 * (primary.P_main - primary.P_main_Whitney)
    primary[
        [
            "case_id",
            "series",
            "pol",
            "model",
            "host_cpw",
            "theta_deg",
            "phi_deg",
            "host_courant_factor",
            "dg_order",
            "fine_cubes_per_host",
            "n",
            "total_dB_Whitney",
            "total_dB",
            "gain_dB",
            "P0_Whitney",
            "P0",
            "P0_gain_pp",
            "P_other_Whitney",
            "P_other",
            "P_main_Whitney",
            "P_main",
            "P_main_gain_pp",
            "min_overlap",
            "kx",
            "xi",
            "normal_flux",
            "dg_cutoff",
            "fundamental_propagates",
            "fit_condition",
            "balance_error",
            "valid",
            "near_null",
        ]
    ].to_csv(dest / "planar_pairs.csv", index=False)
    summary = summarize(primary)
    summary.to_csv(dest / "robustness.csv", index=False)
    print(summary[summary.pol == "pooled"].to_string(index=False))
    diagnostics = {key: float(frame[key].abs().max()) for key in TESTS}
    diagnostics.update(
        planned_directions=248,
        stress_directions=2,
        raw_rows=len(frame),
        valid_rows=int(frame.valid.sum()),
        near_null=int(frame.near_null.sum()),
        double_cases=int(double.case_id.nunique()),
        double_error=float(double.double_r_error.max()),
        odd_harmonic=float(double.odd_max.max()),
        double_drive_error=float(double.double_drive_error.max()),
        principal_load_error=float(flux.relative_load_error.max()),
        propagating_overlap_min=float(flux[flux.propagates].min_overlap.min()),
        zero_sector_closure_max=float(flux.closure.max()),
    )
    write_json(dest / "planar_checks.json", diagnostics)
    mechanism_data = mechanism(frame, root)
    mechanism_data.to_csv(dest / "mechanism.csv", index=False)
    extra = pd.concat([batch(root / name).assign(check=name) for name in CHECKS], ignore_index=True)
    extra[extra.calculation == "half-space"].sort_values(["check", *KEY]).to_csv(
        dest / "convergence.csv", index=False
    )
    angle_plot(frame, dest)
    angle_plot(frame, dest, True)
    mechanism_plot(mechanism_data, dest)
    robustness_plot(primary, dest)


if __name__ == "__main__":
    main()
