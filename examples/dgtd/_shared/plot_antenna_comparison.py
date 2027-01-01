"""Compare tuned antenna reflection or principal-plane directivity."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("antenna", choices=["loop_antenna", "siw_slot_antenna"])
parser.add_argument("--dgtd", type=Path)
parser.add_argument("--comsol", type=Path)
parser.add_argument("--output", type=Path)
parser.add_argument("--far-field", action="store_true", help="Compare directivity cut CSVs instead of reflection")
args = parser.parse_args()
folder = Path(__file__).resolve().parents[1] / args.antenna
loop = args.antenna == "loop_antenna"
if args.far_field:
    reference = args.comsol or folder / "comsol_cuts.csv"
    columns = reference.read_text(encoding="utf8").splitlines()[0].split(",")
    if columns[0] != "angle_deg":
        raise ValueError("Expected an angular directivity CSV")
    comsol = np.loadtxt(reference, skiprows=1, delimiter=",")
    angles = np.deg2rad(comsol[:, 0])
    count = (len(columns) - 1) // 2
    if args.dgtd:
        if args.dgtd.read_text(encoding="utf8").splitlines()[0].split(",") != columns:
            raise ValueError("The planes and frequencies must match. Run DGTD with --comparison.")
        dgtd = np.loadtxt(args.dgtd, skiprows=1, delimiter=",")
        np.testing.assert_array_equal(dgtd[:, 0], comsol[:, 0])
    fig = Figure(figsize=(3.25 * count + 0.7, 7.3))
    fig.subplots_adjust(left=0.095, right=0.97, top=0.82, bottom=0.085, hspace=0.31, wspace=0.32)
    ink = "#163249"
    title = "Split ring" if loop else "SIW slot antenna"
    fig.text(0.035, 0.935, f"{title}   /   Directivity (dBi)", color=ink, weight="bold", fontsize=16)
    for row, plane in enumerate(("xz", "yz")):
        for col in range(count):
            i = 1 + row * count + col
            ax = fig.add_subplot(2, count, i, projection="polar")
            if row == 0:
                label = columns[i].split("_")[1].replace("GHz", " GHz")
                ax.set_title(label, pad=11, color=ink, weight="bold")
            if col == 0:
                ax.text(
                    -0.26,
                    0.5,
                    plane,
                    transform=ax.transAxes,
                    fontsize=14,
                    weight="bold",
                    color=ink,
                    ha="center",
                    va="center",
                )
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            ax.set_thetagrids(np.arange(0, 360, 45), ["0°", "45°", "90°", "135°", "180°", "−135°", "−90°", "−45°"])
            ax.set_rlim(-24, 8)
            ax.set_rticks([-16, -8, 0])
            ax.tick_params(labelsize=8, colors=ink)
            ax.grid(color="#ccd8df")
            ax.spines["polar"].set_color("#90a2af")
            if args.dgtd:
                ax.plot(angles, np.maximum(dgtd[:, i], -24), color="#1168a0", lw=1.9, label="DGTD")
            ax.plot(
                angles,
                np.maximum(comsol[:, i], -24),
                color="#ca4b29",
                lw=1.9,
                ls="--" if args.dgtd else "-",
                label="COMSOL",
            )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.978),
        frameon=False,
        ncol=2,
        handlelength=3,
    )
    fig.text(
        0.52,
        0.012,
        "0° points along +z. Positive angles turn towards +x or +y. The plot floor is −24 dBi.",
        ha="center",
        color=ink,
        fontsize=9,
    )
    output = args.output or Path("far_field.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=175)
    raise SystemExit(0)

args.output = args.output or Path("comparison.png")
fig = Figure(figsize=(8, 4.6), layout="constrained")
ax = fig.subplots()
ax.set_title("Split ring at 50 Ω" if loop else "SIW slot antenna, microstrip mode 1", loc="left", weight="bold", pad=12)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#e1e7ec")
ax.axvline(3.125 if loop else 10, ls=":", color="#788e9c")
for path, solver, style, color in [
    (args.dgtd or folder / "dgtd_tuned.csv", "DGTD", "-", "#1168a0"),
    (args.comsol or folder / "comsol_tuned.csv", "COMSOL", "--o", "#ca4b29"),
]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    f = data["frequency_hz"] / 1e9
    db = 20 * np.log10(abs(data["S11_real"] + 1j * data["S11_imag"]))
    i = db.argmin()
    ax.plot(f, db, style, color=color, lw=2, ms=4, mfc="white", label=f"{solver}    {f[i]:.3f} GHz    {db[i]:.2f} dB")
ax.set(xlim=(2, 4.25) if loop else (8, 12), xlabel="Frequency (GHz)", ylabel="Reflection amplitude (dB)")
ax.set_ylim(top=0)
ax.legend(loc="upper right" if loop else "lower left", frameon=False, title="Sampled minima")
args.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.output, dpi=175)
