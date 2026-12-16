"""Post-hoc sensitivity checks on the weakest returns, principal losses and all grazing and clock rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import sweep
from .charts import BLUE, MUTED, ORANGE, TEAL, heading, plt, save
from .planar_report import KEY, batch, summarize, table

# Do not let re-selection or rounding change the repeat population. Retain
# both polarizations. The earlier loss batches already contain four cases.
EXTRA = {"Y136", "Y145", "Y230", "Y231", "Y246", "S001", "S002"}
EXISTING = {"Y210", "Y219", "Y220", "Y221"}


def cases(root, control):
    plan = {row["case_id"]: row for row in sweep.cases()}
    for name in ("pilot", "angles", "holdout", "transfer"):
        jobs = json.loads((root / name / "manifest.json").read_text())["jobs"]
        plan.update({k: v for k, v in jobs.items() if k.startswith("S")})
    keep = {k for k, v in plan.items() if v["series"] in ("grazing", "clock")} | EXTRA
    if len(keep) != 61 or not keep.issubset(plan):
        raise ValueError("Incomplete case selection")
    jobs = {k: plan[k].copy() for k in sorted(keep)}
    if control == "r5":
        for row in jobs.values():
            row["fine_cubes_per_host"] = "5"
    return jobs


def measurements(root, control):
    expected = cases(root, control)
    parts = []
    for prefix in ("loss", "margin"):
        folder = root / f"{prefix}-{control}"
        manifest = json.loads((folder / "manifest.json").read_text())
        ids = EXISTING if prefix == "loss" else expected.keys() - EXISTING
        if manifest["jobs"] != {k: expected[k] for k in ids}:
            raise ValueError(f"Changed follow-up design in {folder}")
        frames = batch(folder)
        eta = 1e-9 if control == "eta" else 1e-8
        if not (frames.eta == eta).all() or frames.near_null.any():
            raise ValueError(f"Invalid regularizer or a near-null measurement in {folder}")
        parts.append(frames[frames.calculation == "half-space"])
    frame = pd.concat(parts).sort_values(KEY)
    adapted = (
        (frame.host_courant_factor != 1) | (frame.dg_order != 3) | (frame.fine_cubes_per_host != 4)
    )
    paired = frame[frame.model == np.where(adapted, "Clock rule", "Combined")].copy()
    base = frame[frame.model == "Whitney"]
    if len(paired) != 2 * len(expected) or frame.duplicated(KEY).any():
        raise ValueError("Missing or duplicate repeats")
    for col in ("total_dB", "P0", "P_other"):
        paired[col + "_Whitney"] = base[col].to_numpy()
    np.testing.assert_allclose(
        paired.gain_dB, paired.total_dB_Whitney - paired.total_dB, atol=1e-13
    )
    np.testing.assert_allclose(paired.P0_gain_pp, 100 * (paired.P0 - paired.P0_Whitney), atol=1e-13)
    return frame.assign(check=control), paired


def report(root, dest):
    original = table(dest / "planar_pairs.csv")
    keys = ["case_id", "pol"]
    names = [
        "model",
        "fine_cubes_per_host",
        "n",
        "fundamental_propagates",
        "total_dB_Whitney",
        "total_dB",
        "gain_dB",
        "P0_gain_pp",
        "balance_error",
    ]
    reference = original[original.case_id.isin(cases(root, "eta"))]
    result = reference[
        keys
        + ["series", "host_cpw", "theta_deg", "phi_deg", "host_courant_factor", "dg_order"]
        + names
    ]
    parts = []
    for label in ("eta", "r5"):
        frame, paired = measurements(root, label)
        parts.append(frame)
        result = result.merge(
            paired[keys + names], on=keys, validate="one_to_one", suffixes=("", "_" + label)
        )
        delta = paired.merge(reference, on=keys, validate="one_to_one", suffixes=("_test", "_ref"))
        print(
            label,
            len(delta),
            "pairs, max |gain change|",
            (delta.gain_dB_test - delta.gain_dB_ref).abs().max(),
            "dB, gain sign changes",
            (np.sign(delta.gain_dB_test) != np.sign(delta.gain_dB_ref)).sum(),
        )
    if len(result) != 122:
        raise ValueError("Incomplete sensitivity table")
    result.sort_values(keys).to_csv(dest / "margins.csv", index=False)
    pd.concat(parts).to_csv(
        dest / "margin_controls.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


def mesh_plot(data, dest):
    """Compare like-for-like gains and isolate the small values close to grazing."""
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 7.35))
    heading(
        fig,
        "Does the gain survive a finer DG mesh?",
        "P3 with r fine cubes per host edge. Each mesh uses its own clock. Positive gain means less reflected power.",
    )
    fig.subplots_adjust(left=0.10, right=0.97, top=0.79, bottom=0.16, wspace=0.22, hspace=0.51)
    a, b, c, d = axes.flat
    a.set_title("TM at full Courant  ·  6 cells, 0° azimuth", loc="left")
    b.set_title("Same direction near grazing", loc="left")
    c.set_title("Weakest held-out gain  ·  both polarizations", loc="left")
    d.set_title("TM at 55° incidence  ·  6 cells, 45° azimuth", loc="left")
    for ax in axes.flat:
        ax.axhline(0, color=MUTED, lw=1)
    for ax in (a, b):
        ax.set_xlabel("Incidence angle (degrees)")
    a.set_xticks(range(0, 76, 15))
    b.set_xticks([75, 76, 78, 80, 82])
    c.set_xticks([6.4, 7.2, 8.6, 9.4])
    c.set_xlabel("Host cells per wavelength")
    d.set_xticks([0.5, 0.75, 0.9, 1])
    d.set_xlabel("Host Courant factor")
    for ax in (a, c):
        ax.set_ylabel("Gain (dB)")
    for r, color, marker, style in [
        (4, BLUE, "o", "-"),
        (5, ORANGE, "s", "--"),
        (6, TEAL, "^", ":"),
    ]:
        frame = data[data.fine_cubes_per_host == r]
        subset = frame[(frame.pol == "TM") & (frame.host_cpw == 6)]
        cut = subset[(subset.phi_deg == 0) & (subset.host_courant_factor == 1)].sort_values(
            "theta_deg"
        )
        lower, upper = cut[cut.theta_deg <= 75], cut[cut.theta_deg >= 75]
        holdout = frame[frame.series == "holdout"].groupby("host_cpw").gain_dB.min()
        time = subset[(subset.phi_deg == 45) & (subset.theta_deg == 55)].sort_values(
            "host_courant_factor"
        )
        if tuple(map(len, (lower, upper, holdout, time))) != (16, 5, 4, 4):
            raise ValueError(f"Incomplete mesh comparison for r = {r}")
        options = dict(color=color, marker=marker, ls=style, mfc="white", lw=1.5, label=f"r = {r}")
        a.plot(lower.theta_deg, lower.gain_dB, **options)
        b.plot(upper.theta_deg, upper.gain_dB, **options)
        c.plot(holdout.index, holdout, **options)
        d.plot(time.host_courant_factor, time.gain_dB, **options)
        cutoff = upper[~upper.fundamental_propagates]
        if len(cutoff):
            b.scatter(cutoff.theta_deg, cutoff.gain_dB, color=color, marker=marker, zorder=3, s=14)
    fig.legend(
        *a.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.08, 0.038), ncol=3
    )
    fig.text(0.53, 0.05, "Filled markers indicate cutoff of the DG plane wave.", color=MUTED)
    save(fig, dest, "mesh")


def refinement(root, dest, r5=("r5-plan",), r6=("r6-plan",)):
    """Retain every P3/r4 planned input and vary only r, resolving the clock again."""
    design = sweep.cases()[:224]
    keys = ["case_id", "pol"]
    frames, pairs, summaries = [], [], []
    for r, groups in (
        (4, ()),
        (5, ("resolution", "loss-r5", "margin-r5", *r5)),
        (6, r6),
    ):
        expected = {row["case_id"]: dict(row, fine_cubes_per_host=str(r)) for row in design}
        if r == 4:
            data = table(dest / "planar.csv.gz")
        else:
            # When the last planned group was stopped, its complete cases
            # precede a fresh batch with exactly the remaining directions.
            split = r5 if r == 5 else r6
            data = pd.concat(
                [batch(root / name, checkpoint=name in split[:-1]) for name in groups],
                ignore_index=True,
            )
        data = data[(data.calculation == "half-space") & data.case_id.isin(expected)].copy()
        if data.duplicated(KEY).any() or set(data.case_id) != expected.keys():
            raise ValueError(f"Missing or repeated P3/r{r} control")
        for case_id, part in data.groupby("case_id"):
            for field, value in expected[case_id].items():
                if field in ("case_id", "series"):
                    if set(part[field]) != {value}:
                        raise ValueError(f"Wrong label for {case_id}")
                else:
                    np.testing.assert_allclose(part[field], float(value), rtol=0, atol=1e-14)
        if not (data.eta == 1e-8).all() or data.near_null.any() or not data.valid.all():
            raise ValueError(f"Invalid P3/r{r} measurement")
        frames.append(data)
        chosen = data[
            data.model
            == np.where((r == 4) & (data.host_courant_factor == 1), "Combined", "Clock rule")
        ]
        base = data[data.model == "Whitney"]
        fixed = data[data.model == "Combined"]
        common = keys + ["total_dB", "P0", "P_other"]
        pair = chosen.merge(base[common], on=keys, validate="one_to_one", suffixes=("", "_Whitney"))
        pair = pair.merge(
            fixed[keys + ["gain_dB"]], on=keys, validate="one_to_one", suffixes=("", "_fixed")
        )
        if len(pair) != 448 or set(pair.pol) != {"TE", "TM"}:
            raise ValueError("Missing polarization")
        np.testing.assert_allclose(
            pair.gain_dB, pair.total_dB_Whitney - pair.total_dB, atol=1e-13, rtol=0
        )
        pairs.append(pair)
        summaries.append(summarize(pair).assign(r=r))
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(dest / "mesh_summary.csv", index=False)
    print(
        summary[summary.pol == "pooled"][
            ["r", "group", "planned", "improved", "median_gain_dB", "min_gain_dB", "weakest_case"]
        ].to_string(index=False)
    )
    columns = keys + [
        "series",
        "host_cpw",
        "theta_deg",
        "phi_deg",
        "host_courant_factor",
        "fine_cubes_per_host",
        "model",
        "n",
        "alpha",
        "bound",
        "fundamental_propagates",
        "total_dB_Whitney",
        "total_dB",
        "gain_dB",
        "gain_dB_fixed",
        "P0_Whitney",
        "P0",
        "P0_gain_pp",
        "P_other_Whitney",
        "P_other",
        "normal_flux",
        "dg_cutoff",
        "balance_error",
        "complex_R_error",
    ]
    result = pd.concat(pairs, ignore_index=True)[columns].sort_values(
        keys + ["fine_cubes_per_host"]
    )
    result.to_csv(dest / "mesh_pairs.csv", index=False)
    mesh_plot(result, dest)
    repeated = pd.concat(frames[1:], ignore_index=True).sort_values(KEY + ["fine_cubes_per_host"])
    repeated.to_csv(
        dest / "mesh_controls.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--r5", nargs="+", default=["r5-plan"])
    parser.add_argument("--r6", nargs="+", default=["r6-plan"])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--control", choices=("eta", "r5"))
    mode.add_argument("--report", type=Path)
    mode.add_argument("--refinement", type=Path)
    args = parser.parse_args()
    if args.refinement:
        refinement(args.root, args.refinement, args.r5, args.r6)
        return
    if args.report:
        report(args.root, args.report)
        return
    jobs = [v for k, v in cases(args.root, args.control).items() if k not in EXISTING]
    sweep.run(
        args.root / f"margin-{args.control}",
        jobs,
        args.workers,
        1e-9 if args.control == "eta" else 1e-8,
    )


if __name__ == "__main__":
    main()
