"""A microstrip taper feeding a slotted substrate-integrated waveguide."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from matplotlib.figure import Figure
from scipy.constants import epsilon_0

import gprMax as g
from gprMax import cad

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu", type=int, help="CUDA device index, e.g. 0")
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--geometry-only", action="store_true", help="Stop after meshing")
mode.add_argument("--plot-only", action="store_true", help="Reuse the HDF5 results")
parser.add_argument("--output", type=Path, default=Path("runs/siw_slot_antenna"))
parser.add_argument(
    "--comparison",
    action="store_true",
    help="Use the scaled comparison geometry and save reflection and directivity cuts",
)
parser.add_argument(
    "--long-taper", action="store_true",
    help="Use the comparison antenna with a 9.84 mm taper and the same straight input section",
)
parser.add_argument(
    "--very-coarse", action="store_true",
    help="Use a larger air mesh with local interface sizing for the Q2 comparison antenna",
)
parser.add_argument(
    "--edge-size-mm", type=float,
    help="Target in mm on selected metal edges (0.15 with --long-taper, otherwise 0.45)",
)
parser.add_argument(
    "--field-order", type=int, choices=(2, 3),
    help="Field degree for the Q2 comparison (default P2). Both mesh pilots use P1.",
)
args = parser.parse_args()
if args.edge_size_mm is not None and not (0 < args.edge_size_mm < np.inf):
    parser.error("--edge-size-mm must be positive and finite")
if args.long_taper or args.very_coarse or args.edge_size_mm is not None or args.field_order:
    args.comparison = True
order = args.field_order or 2
edge_mm = args.edge_size_mm or (0.15 if args.long_taper else 0.45)
edge_target = edge_mm / 1000
if args.comparison:
    case = "long_taper" if args.long_taper else "comparison"
    args.output = args.output / (case + "_very_coarse" if args.very_coarse else case)
args.output.mkdir(parents=True, exist_ok=True)
stem = args.output / "siw_slot_antenna"
# The taper ends at x = -6 in the drawing. Extend the input side only,
# preserving both the straight section and the clearance to the air boundaries.
mm = (0.82 if args.comparison else 1.0) * 1e-3
extension = 6 if args.long_taper else 0
taper_start = -12 - extension
feed = taper_start - 5
shift = extension * mm

# Model FR-4 with constant conductivity, matched to tan(delta) = 0.02 at 10 GHz.
er = 4.3
sigma = 2 * np.pi * 10e9 * epsilon_0 * er * 0.02
h = 1.6 * mm
board = cad.Box((feed * mm, -6.5 * mm, 0), (12.5 * mm, 6.5 * mm, h), material_id="FR4")
ground = cad.Polygon(
    mm * np.array([(feed, -6.5), (12.5, -6.5), (12.5, 6.5), (feed, 6.5)]),
    material_id="pec",
)
antenna = cad.Assembly().add(board, name="substrate").add(ground, name="ground")

# A 3 mm microstrip widens to 5.6 mm at the mouth of the SIW.
# The lid starts 1 mm before the first two via centres.
outline = mm * np.array(
    [
        (feed, -1.5),
        (taper_start, -1.5),
        (-6, -2.8),
        (-6, -6.5),
        (12.5, -6.5),
        (12.5, 6.5),
        (-6, 6.5),
        (-6, 2.8),
        (taper_start, 1.5),
        (feed, 1.5),
    ]
)
# Offset the longitudinal slot 1.8 mm from the centreline.
slot = mm * np.array([(1, 1.3), (10, 1.3), (10, 2.3), (1, 2.3)])
top = cad.Polygon(outline, holes=(slot,), material_id="pec").translate((0, 0, h))
antenna.add(top, name="slotted_lid_and_taper")

# Two rows of posts confine the guided wave. A third row shorts the far end.
via_centres = [(x, y) for x in range(-5, 12, 2) for y in (-5, 5)]
via_centres += [(11, y) for y in range(-3, 4, 2)]
via_radius = 0.6 * mm
for i, (x, y) in enumerate(via_centres):
    via = cad.Cylinder((x * mm, y * mm, 0), (x * mm, y * mm, h), via_radius, material_id="pec")
    antenna.add(via, name=f"via_{i}")

# The input reference plane is the end of the uniform microstrip.
port_lo = (feed * mm, -6 * mm, 0)
port_hi = (feed * mm, 6 * mm, 6 * mm)
frequencies = (9e9, 10e9, 10.18e9, 11e9) if args.comparison else (8.2e9, 10e9, 11e9)

if not args.comparison:
    cad.save_preview(
        antenna,
        args.output / "geometry.png",
        "Microstrip-fed SIW slot",
        "Microstrip input at left   •   Offset slot and 22 vias through FR-4",
        camera=(-0.60, -1.45, 1.5),
        opacity={"ground": 0.2, "substrate": 0.44, "slotted_lid_and_taper": 0.77},
    )

scene = g.Scene()
scene.add(g.TimeWindow(time=(6e-9 if args.comparison else 4e-9)))
# The late field still affects the deep reflection minimum at 8.2 GHz.
scene.add(g.Convergence(energy_db=-40 if args.comparison else -50))
scene.add(g.OMPThreads(n=3))
domain = g.DGTDDomain((-0.031 - shift, -0.021, -0.015), (0.027, 0.021, 0.018))
# Keep enough triangles around the curved posts to obtain positive Q2 Jacobians.
domain.add(
    g.DGTDMesh(
        preset="very_coarse" if args.very_coarse else "coarse",
        max_frequency=12e9,
        max_size=(4 if args.very_coarse else 2.5) * mm,
        elements_per_wavelength=None if args.very_coarse else 7,
        interface_factor=0.25 if args.very_coarse else None,
        curvature_points=10,
        geometry_order=2 if args.comparison else 1,
    )
)
refinement = False
if args.comparison:
    # Keep the via sampling and maximum edge size on both Q2 pilots.
    # Smaller edge targets can reduce the stable time step during remeshing.
    work_limit = 2.0
    if args.long_taper:
        work_limit = 6.0 if edge_mm < 0.15 else 4.0
    refinement = g.DGTDMeshRefinement(
        pilot_preset="production",
        pilot_duration=1e-9,
        max_passes=2,
        target_size=edge_target,
        max_work_ratio=work_limit,
    )
domain.add(g.DGTDSolver(field_order=order, time_integrator="lts-ab3", lts_levels=4, mesh_refinement=refinement))
domain.add(g.PMLThickness(thickness_m=6 * mm))
domain.add(g.Material(er=er, se=sigma, mr=1, sm=0, id="FR4"))

# Partition the air outside the transform surface to keep its neighbours clear of PML.
domain.add(g.Box(p1=(-0.023 - shift, -0.013, -0.007), p2=(0.019, 0.013, 0.010), material_id="free_space"))
if args.long_taper:
    # Match the exterior PEC block in CST. The matched guide connects only
    # at the aperture and is separate from this physical backing.
    antenna.add(
        cad.Box(((feed - 0.5) * mm, -6 * mm, 0), (feed * mm, 6 * mm, 6 * mm), material_id="pec"),
        name="port_back",
    )
domain.add(antenna)

# Launch the fundamental microstrip mode in the +x direction.
domain.add(
    g.EigenmodeBand(id="band", fmin=8e9, fmax=12e9, points=201 if args.comparison else 81, frequencies=frequencies)
)
domain.add(
    g.EigenmodePort(
        port=1,
        p1=port_lo,
        p2=port_hi,
        direction="+",
        modes=(1,),
        matched=True,
    )
)
domain.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))
domain.add(g.EigenmodeFieldOutput(filename="microstrip", ports=(1,)))
domain.add(g.NTFFSurface(id="box", p1=(-0.021 - shift, -0.011, -0.005), p2=(0.017, 0.011, 0.008), origin=(0, 0, 0)))

# Two complete principal-plane cuts. Negative angles view the opposite azimuth.
angle = np.arange(-180, 181, 3)
theta = np.tile(abs(angle), 2)
phi = np.concatenate([np.where(angle < 0, 180, 0), np.where(angle < 0, 270, 90)])
domain.add(g.NTFFFrequencyTransform("box", "ff", frequencies, save_surface_dft=args.comparison))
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

# The FR-4 mode has complex power. Use the valid travelling-wave coefficients
# for the reflection amplitude. Squared amplitudes alone do not give power.
with h5py.File(stem.with_suffix(".h5")) as f:
    if args.comparison:
        if f["dgtd/convergence"].attrs["reason"] != "converged":
            raise ValueError("The SIW did not reach the −40 dB energy threshold")
        for number in range(1, refinement.max_passes + 1):
            step = f.get(f"dgtd/mesh_refinement/pass_{number}")
            if step is None:
                raise ValueError(f"The saved mesh lacks refinement pass {number}")
            if not step.attrs["accepted"]:
                raise ValueError(f"Refinement pass {number} failed: {step.attrs['reason']}")
            if args.edge_size_mm is not None and not np.allclose(
                step["targets"][:, 3], edge_target, rtol=1e-9, atol=0
            ):
                raise ValueError("The saved edge targets differ from --edge-size-mm")
        if args.field_order is not None and f["dgtd"].attrs["order"] != order:
            raise ValueError("The saved field order differs from --field-order")
    port = f["eigenmode_ports/port1"]
    if not np.allclose(port.attrs["P1"], port_lo, rtol=0, atol=1e-10):
        raise ValueError("The saved input plane does not match this taper")
    freq = port["frequency"][:]
    if not port["coefficient_valid_S"][0].all():
        raise ValueError("Check the incident spectrum and port diagnostics before plotting.")
    s11 = port["S"][0]
    impedance = port["mode_impedance"][0]
    transform = f["ntff/box/frequency/ff"]
    cuts = transform["far_field/cuts"]
    if not (
        np.array_equal(transform["frequencies"][:], frequencies)
        and np.array_equal(cuts["theta"][:], theta)
        and np.array_equal(cuts["phi"][:], phi)
    ):
        raise ValueError("The saved far-field samples do not match this example. Rerun without --plot-only.")
    directivity = cuts["fields/directivity_dbi"][:]
    if directivity.shape != (len(frequencies), len(theta)) or not np.isfinite(directivity).all():
        raise ValueError("The directivity data are incomplete or non-finite.")

np.savetxt(
    args.output / "reflection.csv",
    np.c_[freq, s11.real, s11.imag, impedance.real, impedance.imag],
    header="frequency_hz,S11_real,S11_imag,Zmode_real_ohm,Zmode_imag_ohm",
    delimiter=",",
    comments="",
    fmt="%.10g",
)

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

if args.comparison:
    raise SystemExit(0)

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
fig.suptitle(
    "Microstrip-fed SIW slot on FR-4",
    x=0.09,
    y=0.965,
    ha="left",
    color=ink,
    fontsize=18,
    weight="bold",
)
ax = fig.add_subplot(grid[0, 0])
ax.set_title("Mode 1 reflection amplitude", loc="left", weight="bold", color=ink)
db = 20 * np.log10(abs(s11))
ax.plot(freq / 1e9, db, color=ink, lw=1.9)
for hz, colour in zip(frequencies, colours):
    ax.scatter(hz / 1e9, np.interp(hz, freq, db), color=colour, s=38, zorder=3)
ax.set(xlabel="Frequency (GHz)", ylabel=r"$|S_{11}|$ (dB)", xlim=(freq[0] / 1e9, freq[-1] / 1e9))
ax.grid(color="#dce5e9")

# Display the six P2 samples on each aperture triangle separately so a
# field jump across the strip or the FR-4 surface stays sharp.
with h5py.File(args.output / "microstrip.modes.h5") as f:
    mode = f["ports/1"]
    j = np.argmin(abs(mode["frequencies"][:] - 10e9))
    triangles = mode["vertices"][:][mode["triangles"][:]]
    samples = mode["barycentric"][:] @ triangles
    electric = np.array([mode[f"fields/E{axis}/values"][j, 0] for axis in "xyz"])

nodes = samples.reshape(-1, 3) / mm
faces = 6 * np.arange(len(triangles))[:, None, None] + np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5], [1, 4, 2]])
strength = np.linalg.norm(electric, axis=0).ravel()
level = 20 * np.log10(np.maximum(strength / strength.max(), 1e-3))
ax = fig.add_subplot(grid[0, 1])
ax.set_title("Microstrip mode at 10 GHz", loc="left", weight="bold", color=ink)
image = ax.tripcolor(
    nodes[:, 1],
    nodes[:, 2],
    faces.reshape(-1, 3),
    level,
    shading="gouraud",
    cmap="viridis",
    vmin=-35,
    vmax=0,
)
ax.plot([-1.5, 1.5], [h / mm, h / mm], color="white", lw=2.6)
ax.set(xlabel="y (mm)", ylabel="z (mm)", aspect="equal", xlim=(-6, 6), ylim=(0, 6))
fig.colorbar(image, ax=ax, shrink=0.9, label="Relative |E| (dB)")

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
