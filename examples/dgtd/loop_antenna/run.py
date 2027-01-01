"""A split circular loop with a 50 ohm port in free space."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from matplotlib.figure import Figure

import gprMax as g
from gprMax import cad

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu", type=int, help="CUDA device index, e.g. 0")
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--geometry-only", action="store_true", help="Stop after meshing")
mode.add_argument("--plot-only", action="store_true", help="Reuse the HDF5 results")
parser.add_argument("--output", type=Path, default=Path("runs/loop_antenna"))
parser.add_argument(
    "--comparison", action="store_true", help="Use the tuned COMSOL comparison geometry and save reflection only"
)
args = parser.parse_args()
if args.comparison:
    args.output = args.output / "comparison"
args.output.mkdir(parents=True, exist_ok=True)
stem = args.output / "loop_antenna"
# Scale the antenna drawing and local sizes, keeping the outer air box fixed.
mm = (1.104 if args.comparison else 1.0) * 1e-3

# The straight wire runs along u (+y). The bend axis v is parallel to z.
radius = 15 * mm
wire_radius = 1.25 * mm
gap = 3 * mm
half_length = np.pi * radius - gap / 4
frame = cad.WCS(origin=(-radius, 0, 0), u=(0, 1, 0), normal=(1, 0, 0))
wire = cad.Cylinder(
    (-half_length, 0, 0),
    (half_length, 0, 0),
    wire_radius,
    wcs=frame,
    material_id="pec",
)
bent = wire.bend(radius, wcs=frame)

# Trim the angled ends into parallel contact faces 3 mm apart.
cut = cad.Box((0, -gap / 2, -2 * wire_radius), (2 * radius, gap / 2, 2 * wire_radius))
loop = bent.subtract(cut)
antenna = cad.Assembly().add(loop, name="loop")

# Place the line where the wire centreline meets the two contact planes.
feed_x = np.sqrt(radius**2 - (gap / 2) ** 2)
start = (feed_x, -gap / 2, 0)
end = (feed_x, gap / 2, 0)
antenna.add_marker("port1", start, end)
frequencies = (2.5e9, 3.0e9, 3.5e9)

if not args.comparison:
    cad.save_preview(
        antenna,
        args.output / "geometry.png",
        "Bent-wire loop",
        "15 mm bend radius   •   2.5 mm wire diameter   •   3 mm feed gap in red",
        camera=(1, -0.64, 0.96),
    )

scene = g.Scene()
scene.add(g.TimeWindow(time=(2.6e-9 if args.comparison else 4e-9)))
scene.add(g.OMPThreads(n=3))
domain = g.DGTDDomain((-0.046, -0.046, -0.036), (0.046, 0.046, 0.036))
domain.add(
    g.DGTDMesh(
        preset="coarse",
        max_frequency=4.55e9 if args.comparison else 5e9,
        max_size=5.5 * mm,
        curvature_points=14,
        geometry_order=2,
    )
)
domain.add(g.DGTDSolver(field_order=2, time_integrator="lts-ab3", lts_levels=4))
domain.add(g.PMLThickness(thickness_m=12 * mm))

# Partition the air outside the transform surface to keep its neighbours clear of PML.
domain.add(g.Box(p1=(-0.029, -0.029, -0.019), p2=(0.029, 0.029, 0.019), material_id="free_space"))
domain.add(antenna)
domain.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
domain.add(
    g.TransmissionLine(
        p1=start,
        p2=end,
        radius=0.30 * mm,
        resistance=50,
        waveform_id="pulse",
    )
)
if not args.comparison:
    domain.add(g.NTFFSurface(id="box", p1=(-0.024, -0.024, -0.014), p2=(0.024, 0.024, 0.014), origin=(0, 0, 0)))

    # Two complete principal-plane cuts. Negative angles view the opposite azimuth.
    angle = np.arange(-180, 181, 3)
    theta = np.tile(abs(angle), 2)
    phi = np.concatenate([np.where(angle < 0, 180, 0), np.where(angle < 0, 270, 90)])
    domain.add(g.NTFFFrequencyTransform("box", "ff", frequencies, save_surface_dft=False))
    domain.add(
        g.NTFFFarField(
            id="cuts",
            transform_id="ff",
            theta=theta,
            phi=phi,
            outputs=("directivity_dbi", "Etheta", "Ephi"),
        )
    )
scene.add(domain)

if not args.plot_only:
    g.run(
        scenes=[scene],
        outputfile=stem,
        geometry_only=args.geometry_only,
        gpu=None if args.gpu is None else [args.gpu],
    )
    if args.geometry_only:
        raise SystemExit(0)

# Voltage and current use the same sampling times. Transform both at each
# frequency so the DFT time step cancels in the impedance ratio.
with h5py.File(stem.with_suffix(".h5")) as f:
    line = f["tls/tl1"]
    time = line["time"][:]
    voltage = line["Vtotal"][:]
    current = line["Itotal"][:]
    if not args.comparison:
        directivity = f["ntff/box/frequency/ff/far_field/cuts/fields/directivity_dbi"][:]

freq = np.linspace(2.0e9, 4.25e9, 451 if args.comparison else 91)
impedance = np.empty(len(freq), dtype=complex)
for i, hz in enumerate(freq):
    phase = np.exp(-2j * np.pi * hz * time)
    impedance[i] = (phase @ voltage) / (phase @ current)
s11 = (impedance - 50) / (impedance + 50)
np.savetxt(
    args.output / "reflection.csv",
    np.c_[freq, impedance.real, impedance.imag, s11.real, s11.imag],
    header="frequency_hz,R_ohm,X_ohm,S11_real,S11_imag",
    delimiter=",",
    comments="",
    fmt="%.10g",
)

if args.comparison:
    raise SystemExit(0)

# Keep all angular samples, including values below the polar plot floor.
xz, yz = np.split(directivity, 2, axis=1)
columns = [f"{plane}_{hz/1e9:g}GHz_dBi" for plane in ("xz", "yz") for hz in frequencies]
np.savetxt(
    args.output / "cuts.csv",
    np.column_stack((angle, xz.T, yz.T)),
    delimiter=",",
    header="angle_deg," + ",".join(columns),
    comments="",
    fmt="%.10g",
)

ink = "#153247"
colours = ("#087c89", "#d06224", "#6149a3")
fig = Figure(figsize=(10.4, 8.2), facecolor="white")
grid = fig.add_gridspec(
    2,
    2,
    height_ratios=(1, 1.42),
    left=0.09,
    right=0.965,
    wspace=0.32,
    top=0.86,
    bottom=0.11,
    hspace=0.53,
)
fig.suptitle("Bent-wire loop", x=0.09, y=0.965, ha="left", color=ink, fontsize=18, weight="bold")
ax = fig.add_subplot(grid[0, 0])
ax.set_title("Reflection at 50 Ω", loc="left", weight="bold", color=ink)
db = 20 * np.log10(abs(s11))
ax.plot(freq / 1e9, db, color=ink, lw=1.9)
for hz, colour in zip(frequencies, colours):
    ax.scatter(hz / 1e9, np.interp(hz, freq, db), color=colour, s=38, zorder=3)
ax.set(xlabel="Frequency (GHz)", ylabel=r"$|S_{11}|$ (dB)", xlim=(freq[0] / 1e9, freq[-1] / 1e9))
ax.grid(color="#dce5e9")

ax = fig.add_subplot(grid[0, 1])
ax.set_title("Input impedance at the gap", loc="left", weight="bold", color=ink)
ax.plot(freq / 1e9, impedance.real, label="Resistance", color=colours[0], lw=1.9)
ax.plot(freq / 1e9, impedance.imag, label="Reactance", color=colours[1], lw=1.9)
ax.set(xlabel="Frequency (GHz)", ylabel="Impedance (Ω)", xlim=(freq[0] / 1e9, freq[-1] / 1e9))
ax.axhline(0, color=ink, lw=0.7)
ax.grid(color="#dce5e9")
ax.legend(frameon=False, fontsize=9)

for j, (name, cut) in enumerate([("xz", xz), ("yz", yz)]):
    ax = fig.add_subplot(grid[1, j], projection="polar")
    ax.set_title(f"{name} directivity (dBi)", color=ink, weight="bold", pad=16)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.arange(0, 360, 45), ["0°", "45°", "90°", "135°", "180°", "−135°", "−90°", "−45°"])
    ax.set_rlim(-24, 8)
    ax.set_rticks([-16, -8, 0])
    ax.tick_params(labelsize=9)
    ax.grid(color="#cbd9df")
    for hz, values, colour in zip(frequencies, cut, colours):
        ax.plot(
            np.radians(angle),
            np.maximum(values, -24),
            color=colour,
            lw=1.8,
            label=f"{hz/1e9:g} GHz",
        )
fig.legend(
    *ax.get_legend_handles_labels(),
    loc="lower center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.005),
)
fig.savefig(args.output / "result.png", dpi=165)
