"""Consistent styling and vector / preview output for the validation report."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

INK = "#243448"
MUTED = "#54667b"
TEAL = "#00796d"
BRICK = "#b64935"
ORANGE = "#d88015"
BLUE = "#3466ae"
VIOLET = "#815897"
COLORS = {
    "Whitney": INK,
    "Temporal": ORANGE,
    "Spatial": BLUE,
    "Combined": TEAL,
    "Clock rule": TEAL,
    "One row": VIOLET,
    "none": INK,
    "three-row": TEAL,
}
LABELS = {
    "Whitney": "Whitney",
    "Temporal": "Time only",
    "Spatial": "Rows only",
    "Combined": "Both",
    "One row": "One row",
    "Clock rule": "Clock correction",
    "none": "Whitney",
    "three-row": "Three rows",
}
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "figure.dpi": 100,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bcc6ce",
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.titlepad": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e3e9ed",
        "grid.linewidth": 0.65,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "legend.borderaxespad": 0.2,
        "lines.linewidth": 1.6,
        "lines.markersize": 4,
    }
)


def heading(fig, title, description, left=0.07):
    fig.text(left, 0.96, title, size=15, weight="bold", va="top")
    fig.text(left, 0.903, description, size=9.5, color=MUTED, va="top")


def save(fig, dest, name):
    for ext, options in [("png", dict(dpi=175)), ("pdf", dict(metadata={"CreationDate": None}))]:
        fig.savefig(dest / f"{name}.{ext}", **options)
    plt.close(fig)
