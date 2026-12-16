"""Measure magnetic divergence on entire exterior volumes and individual rings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .charts import BLUE, INK, TEAL, ORANGE, heading, plt, save

CASES = {
    "vacuum": "Vacuum",
    "loaded": "Dielectric",
    "pec": "PEC",
    "random": "Random",
    "graded": "Graded",
    "large": "Large",
    "aligned": "Aligned",
}
REGIONS = ("face", "edge", "rows", "outside")
KEYS = ["case", "method", "phase", "field", "step"]


def combine(traces):
    """Pool squared flux differences and squared field norms over disjoint cells."""
    if (
        set(traces.region) != set(REGIONS)
        or traces.duplicated([*KEYS, "region"]).any()
        or not np.isfinite(traces.select_dtypes("number")).all().all()
        or (traces.norm <= 0).any()
        or (traces.relative_change < 0).any()
    ):
        raise ValueError("Missing or invalid cell group")
    squared = traces.assign(
        scale=traces.norm**2,
        numerator=(traces.norm * traces.relative_change) ** 2,
        divergence=(traces.norm * traces.relative_divergence) ** 2,
    )
    totals = squared.groupby(KEYS, as_index=False).agg(
        cells=("cells", "sum"),
        groups=("cells", "size"),
        denominator=("scale", "sum"),
        numerator=("numerator", "sum"),
        divergence=("divergence", "sum"),
    )
    if not (totals.groups == len(REGIONS)).all():
        raise ValueError("Incomplete magnetic trace")
    width = np.where(totals.case.isin(["large", "aligned"]), 4, 2)
    np.testing.assert_array_equal(totals.cells, 20**3 - width**3)
    totals["relative_change"] = np.sqrt(totals.numerator / totals.denominator)
    totals["relative_divergence"] = np.sqrt(totals.divergence / totals.denominator)
    totals["norm"] = np.sqrt(totals.denominator)
    return totals.drop(columns=["groups", "numerator", "divergence", "denominator"])


def plot(traces, totals, dest):
    fig, (ax, other) = plt.subplots(
        1, 2, figsize=(11.9, 5.5), gridspec_kw={"width_ratios": [1.23, 1]}
    )
    fig.subplots_adjust(left=0.075, right=0.972, top=0.74, bottom=0.21, wspace=0.32)
    heading(
        fig,
        "Magnetic flux in the exterior Yee cells",
        "Physical flux with three rows, sampled at integer steps. Each norm uses the same cells for the field and its divergence.",
    )

    def select(data):
        return data[
            (data.method == "three-row") & (data.phase == "full") & (data.field == "physical")
        ]

    traces, totals = select(traces), select(totals)
    face = traces[traces.region == "face"]
    lines = [
        (face, "Face neighbors", ORANGE),
        (traces[traces.region == "edge"], "Edge neighbors", BLUE),
        (traces[traces.region == "rows"], "Other corrected cells", TEAL),
        (totals, "Entire exterior", INK),
    ]
    for group, name, color in lines:
        d = group[group.case == "vacuum"].sort_values("step")
        ax.plot(d.step, d.relative_change, color=color, label=name, lw=1.3)
    ax.set_title("Vacuum  ·  Two-cell box", loc="left")
    ax.set_xlabel("Host step")
    ax.set_ylabel("Normalized divergence")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    other.set_title("Maximum sampled change", loc="left")
    y = np.arange(len(CASES))
    for j, (group, name, color) in enumerate([lines[0], lines[-1]]):
        heights = group.groupby("case").relative_change.max().loc[list(CASES)]
        other.barh(y + (0.5 - j) * 0.36, heights, height=0.34, color=color, label=name)
    other.set_yticks(y, labels=list(CASES.values()))
    other.invert_yaxis()
    other.set_xlabel("Change from zero or from the initial random sample")
    other.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    save(fig, dest, "flux_regions")


def report(dest):
    traces = pd.read_csv(dest / "flux_closure.csv.gz")
    totals = combine(traces)
    key = KEYS[:-1]
    stats = totals.groupby(key, as_index=False).agg(
        cells=("cells", "first"),
        samples=("step", "size"),
        max_change=("relative_change", "max"),
        max_divergence=("relative_divergence", "max"),
    )
    if len(stats) != len(CASES) * 8 or set(stats.case) != set(CASES):
        raise ValueError("Missing exterior comparison")
    stats.to_csv(dest / "flux_exterior.csv", index=False)
    totals.to_csv(
        dest / "flux_exterior.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )
    plot(traces, totals, dest)
    print(stats.groupby(["method", "phase", "field"]).max_change.max())
    print(stats.query("method=='three-row' and field=='physical'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    report(parser.parse_args().dest)
