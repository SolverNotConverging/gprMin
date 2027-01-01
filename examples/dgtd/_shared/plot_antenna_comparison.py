"""Plot the tuned antenna reflection at each solver's own sample frequencies."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("antenna", choices=["loop_antenna", "siw_slot_antenna"])
parser.add_argument("--dgtd", type=Path)
parser.add_argument("--comsol", type=Path)
parser.add_argument("--output", type=Path, default=Path("comparison.png"))
args = parser.parse_args()
folder = Path(__file__).resolve().parents[1] / args.antenna
loop = args.antenna == "loop_antenna"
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
