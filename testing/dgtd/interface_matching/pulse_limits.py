"""Separate early returns of a unit impulse from errors in the fitted pulse."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import LogLocator

from .charts import BLUE, VIOLET, COLORS, INK, MUTED, heading, plt, save
from .echo_bound import RECORDS
from .planar_report import table

MEASURES = {
    "uniform": "Uniform line",
    "depth": "Strip depth",
    "source": "Source location",
    "planes": "Probe planes",
    "tail": "Tail duration",
    "periodic": "Periodic reference",
}


def comparison(data, model, pol):
    """Use both complex coefficients. Change one factor per comparison."""
    short, deep = data.depth.min(), data.depth.max()
    runs = data[(data.steps == data.steps.max()) & (data.pol == pol)]

    def channel(depth, kind):
        values = runs[(runs.depth == depth) & (runs.model == kind)].sort_values("source")
        if list(values.source) != [18, 26]:
            raise ValueError("Need paired sources at 18 and 26 cells")
        return values

    def amplitudes(rows):
        return np.stack([rows[c + "_re"] + 1j * rows[c + "_im"] for c in ("co", "cross")])

    cases = channel(deep, model)
    control = amplitudes(cases)
    delta = abs(amplitudes(channel(short, model)) - control)
    return dict(
        model=model,
        pol=pol,
        steps=int(data.steps.max()),
        short=short,
        deep=deep,
        near_null=bool(cases.near_null.any()),
        uniform=abs(amplitudes(channel(deep, "Uniform"))).max(),
        depth=delta.max(),
        source=abs(control[:, 0] - control[:, 1]).max(),
        planes=cases.moved_probes.max(),
        tail=cases.tail_change.max(),
        periodic=cases.complex_error.max(),
    )


def summarize(data, echo, checks):
    (case,) = data.case_id.unique()
    depth, steps = RECORDS[case]
    if depth != data.depth.max() or steps != data.steps.max() or len(echo) != steps:
        raise ValueError("Wrong stack or record length")
    if not np.isfinite(echo).all().all() or (echo < 0).any().any():
        raise ValueError("Invalid impulse differences")
    np.testing.assert_array_equal(echo.host_step, np.arange(steps))
    for row in checks.itertuples():
        diff = echo[f"d{row.depth}_vs_d{depth}"].to_numpy()
        hits = np.flatnonzero(diff > 1e-12)
        if not len(hits) or hits[0] != row.first_step_over_1e_12:
            raise ValueError("Unexpected onset of far-end return")
        np.testing.assert_allclose(diff.max(), row.max_impulse_change, rtol=1e-12, atol=0)

    models = [m for m in data.model.unique() if m != "Uniform"]
    frame = pd.DataFrame(comparison(data, m, pol) for m in models for pol in ("TE", "TM"))
    if not np.isfinite(frame[list(MEASURES)]).all().all():
        raise ArithmeticError("Invalid fitted pulse")
    np.testing.assert_allclose(
        frame.depth.max(),
        checks.loc[checks.depth == data.depth.min(), "max_R_change"].item(),
        rtol=1e-10,
        atol=1e-20,
    )
    return frame.assign(case_id=case)


def show_echo(ax, case, echo, checks):
    depth, steps = RECORDS[case]
    for i, row in enumerate(checks.sort_values("depth").itertuples()):
        values = echo[f"d{row.depth}_vs_d{depth}"].to_numpy()
        first = int(row.first_step_over_1e_12)
        color = (BLUE, VIOLET)[i]
        ax.semilogy(
            echo.host_step,
            np.where(values >= 1e-18, values, np.nan),
            color=color,
            lw=0.85,
            label=f"{row.depth:,} vs {depth:,} cubes",
        )
        ax.scatter(first, values[first], s=24, facecolors="white", edgecolors=color, zorder=5)
        ax.annotate(
            str(first),
            (first, values[first]),
            xytext=(-6, 7),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            weight="bold",
            color=color,
        )
    ax.axhline(1e-12, ls="--", lw=0.9, color=MUTED, zorder=0)
    ax.set_ylim(1e-18, 1e-2)
    ax.set_xlim(0, steps)
    ax.set_xticks(np.linspace(0, steps, 5, dtype=int))
    ax.set_yticks(10.0 ** np.arange(-18, -1, 4))
    ax.set_title(f"{case}  ·  Unit impulse difference", loc="left")
    ax.set_ylabel("Largest entry per host step")
    ax.legend(loc="upper left", fontsize=8.5)


def show_fit(ax, case, values, pol, profile):
    selected = values[values.pol == pol].set_index("model")
    y = np.arange(len(MEASURES))
    for method, marker, offset, title in (
        ("Whitney", "o", -0.11, "Whitney"),
        (profile, "D", 0.11, "Three rows"),
    ):
        sample = selected.loc[method, list(MEASURES)].to_numpy(float)
        if np.min(sample) <= 0:
            raise ValueError("Need nonzero measured changes for the logarithmic plot")
        ax.scatter(
            sample, y + offset, color=COLORS[method], marker=marker, s=21, label=title, zorder=3
        )
    ax.set_xscale("log")
    ax.set_yticks(y, list(MEASURES.values()))
    ax.set_ylim(len(y) - 0.4, -0.55)
    ax.set_title(f"{case}  ·  {pol} reflection amplitude", loc="left")
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=7))
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_axisbelow(True)


def plot(panels, dest):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4))
    fig.subplots_adjust(left=0.092, right=0.97, bottom=0.17, top=0.805, hspace=0.38, wspace=0.41)
    heading(
        fig,
        "Pulse accuracy  ·  Finite depth and finite observation",
        "Circles at left mark the first difference above 10⁻¹². Points at right use full records and the larger of the co- and cross-polarized changes.",
    )
    for i, (case, echo, checks, data, pol, profile) in enumerate(panels):
        show_echo(axes[i, 0], case, echo, checks)
        show_fit(axes[i, 1], case, data, pol, profile)
    bottom = min(ax.get_xlim()[0] for ax in axes[:, 1])
    top = max(ax.get_xlim()[1] for ax in axes[:, 1])
    for ax in axes[:, 1]:
        ax.set_xlim(bottom, top)
    axes[-1, 0].set_xlabel("Host step")
    axes[-1, 1].set_xlabel("Absolute amplitude or amplitude change")
    fig.legend(
        *axes[0, 1].get_legend_handles_labels(),
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.75, 0.035),
    )
    fig.text(
        0.092,
        0.049,
        "Uniform line = numerical floor. Periodic reference = difference from the half-space solution.",
        size=8.6,
        color=INK,
    )
    save(fig, dest, "pulse_limits")


def read(path, case, pol, profile):
    data = table(path / "pulse.csv")
    echo = table(path / "pulse_echo.csv")
    checks = table(path / "pulse_depth.csv")
    if set(data.case_id) != {case} or sorted(checks.depth) != sorted(
        set(data.depth) - {data.depth.max()}
    ):
        raise ValueError("Incomplete depth comparisons")
    summary = summarize(data, echo, checks)
    return case, echo, checks, summary, pol, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    path = parser.parse_args().dest
    panels = [read(path, "Y005", "TE", "Combined"), read(path / "Y219", "Y219", "TM", "Clock rule")]
    results = pd.concat([p[3] for p in panels], ignore_index=True)
    results.to_csv(path / "pulse_limits.csv", index=False)
    plot(panels, path)


if __name__ == "__main__":
    main()
