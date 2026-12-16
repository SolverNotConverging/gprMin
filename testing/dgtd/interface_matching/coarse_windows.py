"""Check acquisition duration and PML thickness together on the coarse sphere."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .charts import COLORS, LABELS, heading, plt, save
from .finite_report import DIR, METHODS, load, table_of_runs
from .window_report import checked, compare, series
from .scattering import rms_error


def differences(patterns, method, factors):
    """Compare unrounded angular patterns at common frequencies and times."""
    key = "pec_" + method
    patterns_rcs, errors = [], []
    for group in patterns:
        field, incident = group[key], group[key + "_inc"]
        norm = np.sum(abs(incident) ** 2, axis=-1)
        rcs = 4 * np.pi * np.sum(abs(field) ** 2, axis=-1) / norm[:, :, None]
        if norm.min() <= 0 or not np.isfinite(rcs).all():
            raise ArithmeticError("Invalid incident or far field")
        patterns_rcs.append(rcs)
        errors.append(rms_error(rcs, group["mie"]))
    for name in ("step", "frequency", "mie", "angle"):
        np.testing.assert_array_equal(patterns[0][name], patterns[1][name])
    denom = np.linalg.norm(patterns[0]["mie"], axis=-1)
    motion = np.linalg.norm(patterns_rcs[0] - patterns_rcs[1], axis=-1) / denom
    freq = patterns[0]["frequency"]
    if len(factors) != len(motion) or 1 not in factors:
        raise ValueError("Inconsistent observation windows")
    rows = []
    for i, factor in enumerate(factors):
        entry = pd.DataFrame(
            dict(
                method=method,
                record=factor,
                window_ns=3.2 * factor,
                frequency_hz=freq,
                pml_pattern_change=motion[i],
                error_8=errors[0][i],
                error_12=errors[1][i],
            )
        )
        if factor / 2 in factors:
            j = factors.index(factor / 2)
            for width, curve in zip((8, 12), patterns_rcs):
                entry[f"doubling_{width}"] = np.linalg.norm(curve[i] - curve[j], axis=-1) / denom
        rows.append(entry)
    return pd.concat(rows, ignore_index=True)


def averaged(patterns, method, factors):
    """Compare equal-weight sums of nine *complex* DFTs over the last half."""
    key = "pec_" + method
    entries = []
    previous = {}
    factors = np.asarray(factors)
    for stop in (64, 128):
        which = np.flatnonzero((factors >= stop // 2) & (factors <= stop))
        np.testing.assert_array_equal(factors[which], np.linspace(stop // 2, stop, 9))
        pair = []
        for width, group in zip((8, 12), patterns, strict=True):
            far, incident = group[key][which], group[key + "_inc"][which]
            truth = group["mie"]
            norm = np.linalg.norm(truth, axis=-1)

            def cross_section(field, drive):
                src = (abs(drive) ** 2).sum(axis=-1)
                if not np.all((src > 0) & (src >= 1e-4 * src.max())):
                    raise ArithmeticError("Invalid tapered incident field")
                return 4 * np.pi * (abs(field) ** 2).sum(axis=-1) / src[:, None]

            rect = cross_section(far[-1], incident[-1])
            tapered = cross_section(far.mean(axis=0), incident.mean(axis=0))
            if not np.isfinite(tapered).all():
                raise ArithmeticError("Nonfinite prefix average")
            row = pd.DataFrame(
                dict(
                    method=method,
                    pml=width,
                    record=stop,
                    window_ns=3.2 * stop,
                    frequency_hz=group["frequency"],
                    count=len(which),
                    rectangular_error=rms_error(rect, truth),
                    averaged_error=rms_error(tapered, truth),
                    change_from_rectangular=np.linalg.norm(tapered - rect, axis=-1) / norm,
                )
            )
            if width in previous:
                row["doubling"] = np.linalg.norm(tapered - previous[width], axis=-1) / norm
            previous[width] = tapered
            pair.append(row)
        motion = np.linalg.norm(previous[8] - previous[12], axis=-1) / norm
        entries.extend(row.assign(pml_pattern_change=motion) for row in pair)
    return pd.concat(entries, ignore_index=True)


def batches(pairs):
    """Accept one complete batch per thickness or one per thickness and direction."""
    if len(pairs) not in (2, 4) or len(set(pairs)) != len(pairs):
        raise ValueError("Need distinct batches for both thicknesses and both directions")
    directions = (None,) if len(pairs) == 2 else ("axial", "face")
    scheme = ((pml, direction) for pml in (8, 12) for direction in directions)
    for (pml, direction), group in zip(scheme, pairs, strict=True):
        yield pml, direction, group


def study(root, pairs, references):
    originals = {}
    for group in references:
        parent = root / group
        records, fields = load(parent)
        for key, info in records.items():
            if info["case"]["band"] == "coarse" and info["method"] in METHODS:
                if key in originals:
                    raise ValueError(f"Duplicate short comparison {key}")
                originals[key] = parent, info, fields[key]
    run_tables, checks, tables, traces = [], [], [], []
    arrays, curves = {}, {}
    for thickness, selected, group in batches(pairs):
        folder = root / group
        data = checked(folder, thickness, selected)
        runs = table_of_runs(data[0])
        directions = ("axial", "face") if selected is None else (selected,)
        if set(runs.pml) != {thickness} or set(runs.direction) != set(directions):
            raise ValueError("Incorrect PML or direction")
        run_tables.append(runs.assign(batch=group))
        checks.extend(compare(folder, data, originals))
        for direction in directions:
            keys = list(runs.loc[runs.direction == direction, "run"])
            subset = tuple({key: group_data[key] for key in keys} for group_data in data)
            frame, trace, signals = series(folder, subset)
            tables.append(frame.assign(pml=thickness, direction=direction))
            traces.append(trace.assign(pml=thickness, direction=direction))
            arrays.update({f"{direction}_{thickness}_{k}": v for k, v in signals.items()})
            curves[direction, thickness] = signals
    runs = pd.concat(run_tables, ignore_index=True)
    if runs.record.nunique() != 1 or runs.record.min() < 32 or len(checks) != 56:
        raise ValueError("Expected complete doubled windows and all 56 independent controls")
    for _, part in runs.groupby("target"):
        for name in (
            "order",
            "mesh_hash",
            "mesh_file_sha256",
            "tets",
            "n",
            "dt",
            "fine_dt",
            "steps",
            "backend",
        ):
            if part[name].nunique() != 1:
                raise ValueError(f"Changed {name} between acquisitions")
    table = pd.concat(tables, ignore_index=True)
    if table.duplicated(["target", "direction", "pml", "record", "frequency_hz", "method"]).any():
        raise ValueError("Duplicate coarse measurement")
    return runs, pd.DataFrame(checks), table, pd.concat(traces, ignore_index=True), curves, arrays


def plot(frame, sensitivity, dest):
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.79, bottom=0.18, hspace=0.32, wspace=0.1)
    heading(
        fig,
        "Coarse sphere  ·  Record length and PML",
        "Top    Band RMS over three frequencies, 8 PML cells          Bottom    Largest angular pattern change relative to Mie",
    )
    for j, direction in enumerate(("axial", "face")):
        upper, lower = axes[:, j]
        upper.set_title(DIR[direction] + " illumination", loc="left")
        for method in METHODS:
            t = frame[
                (frame.direction == direction)
                & (frame.target == "pec")
                & (frame.pml == 8)
                & (frame.method == method)
            ]
            group = sensitivity[
                (sensitivity.direction == direction) & (sensitivity.method == method)
            ]
            line = t.groupby("window_ns").error.apply(lambda x: np.sqrt(np.mean(x**2)))
            color = COLORS[method]
            upper.plot(line.index, 100 * line, marker="o", ms=3, color=color, label=LABELS[method])
            for key, ls, text in (
                ("doubling_8", "-", "twice the time"),
                ("pml_pattern_change", "--", "12 PML cells"),
            ):
                diff = group.groupby("window_ns")[key].max().dropna()
                lower.semilogy(
                    diff.index,
                    100 * diff,
                    ls=ls,
                    color=color,
                    marker="o",
                    ms=3,
                    label=f"{LABELS[method]}, {text}",
                )
        lower.set_xscale("log", base=2)
        ticks = 3.2 * 2 ** np.arange(1 + int(np.log2(t.record.max())))
        lower.set_xticks(ticks, [f"{x:g}" for x in ticks])
        lower.set_xlabel("Record length (ns)")
    axes[0, 0].set_ylabel("Relative Mie error (%)")
    axes[0, 0].set_ylim(bottom=0)
    axes[1, 0].set_ylabel("Maximum change (%)")
    fig.legend(
        *axes[1, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.034),
    )
    save(fig, dest, "coarse_windows")


def report(root, dest, pairs, references):
    runs, checks, table, traces, curves, arrays = study(root, pairs, references)
    factors = sorted(table.record.unique())
    comparison = pd.concat(
        [
            differences([curves[direction, p] for p in (8, 12)], method, factors).assign(
                direction=direction
            )
            for direction in ("axial", "face")
            for method in METHODS
        ],
        ignore_index=True,
    )
    for width in (8, 12):
        keys = ["method", "direction", "frequency_hz", "record"]
        prev = table[(table.pml == width) & (table.target == "pec")].set_index(keys)
        other = comparison.set_index(keys)
        np.testing.assert_allclose(
            prev.error, other.loc[prev.index, f"error_{width}"], rtol=1e-12, atol=1e-15
        )
    dest.mkdir(parents=True, exist_ok=True)
    if max(factors) >= 128:
        taper = pd.concat(
            [
                averaged([curves[direction, p] for p in (8, 12)], method, factors).assign(
                    direction=direction
                )
                for direction in ("axial", "face")
                for method in METHODS
            ],
            ignore_index=True,
        )
        cols = ["direction", "pml", "method", "frequency_hz", "record"]
        plain = table[table.target == "pec"].set_index(cols).error
        np.testing.assert_allclose(
            taper.rectangular_error, plain.loc[taper.set_index(cols).index], rtol=2e-12
        )
        taper.to_csv(dest / "coarse_window_averages.csv", index=False)
    for name, block in (
        ("runs", runs),
        ("checks", checks),
        ("metrics", table),
        ("tail", traces),
        ("change", comparison),
    ):
        block.to_csv(dest / f"coarse_window_{name}.csv", index=False)
    np.savez_compressed(dest / "coarse_window_patterns.npz", **arrays)
    plot(table, comparison, dest)
    print(
        100
        * comparison[comparison.record == max(factors)]
        .groupby(["direction", "method"])[["pml_pattern_change", "doubling_8", "doubling_12"]]
        .max()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--batches",
        nargs="+",
        default=["windows-coarse8", "windows-coarse12"],
        help="PML 8 and 12 in order, optionally split each into axial then face",
    )
    parser.add_argument("--references", nargs="+", default=["spheres-gpu", "longer", "tails"])
    args = parser.parse_args()
    report(args.root, args.dest, args.batches, args.references)
