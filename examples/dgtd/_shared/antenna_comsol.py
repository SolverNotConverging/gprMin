"""Run a tuned antenna in COMSOL RF 6.4 with MPh. All geometry uses millimetres."""

import argparse
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("antenna", choices=["loop_antenna", "siw_slot_antenna"])
parser.add_argument("output", type=Path, help="New CSV file")
parser.add_argument("--fine", action="store_true", help="Use the finer fixed mesh")
parser.add_argument("--adaptive", action="store_true", help="Check the SIW dip on two adapted meshes")
parser.add_argument("--cores", type=int, default=6)
parser.add_argument("--far-field", action="store_true", help="Write principal-plane directivity cuts in dBi")
parser.add_argument("--long-taper", action="store_true", help="Use the 9.84 mm SIW taper")
args = parser.parse_args()
if args.long_taper and args.antenna != "siw_slot_antenna":
    parser.error("--long-taper applies to the SIW slot antenna only")
if args.far_field and args.adaptive:
    parser.error("Run the reflection mesh check separately from --far-field")
if args.adaptive and (args.antenna != "siw_slot_antenna" or args.fine):
    parser.error("--adaptive requires the SIW and its original starting mesh")
out = args.output
if out.exists():
    parser.error("Choose a new output file")
out.parent.mkdir(parents=True, exist_ok=True)
fine = args.fine

import mph

mph.option("session", "stand-alone")
client = mph.start(cores=args.cores)
m = client.create()
c = m.java.component().create("comp1", True)
g = c.geom().create("geom1", 3)
g.lengthUnit("mm")
em = c.physics().create("emw", "ElectromagneticWaves", "geom1")
assert em.prop("ShapeProperty").getString("order_electricfield") == "2"


def block(name, p, size):
    obj = g.create(name, "Block")
    obj.set("pos", list(map(float, p)))
    obj.set("size", list(map(float, size)))


def op(name, kind, first, second=None):
    obj = g.create(name, kind)
    obj.selection("input").set(first)
    if second:
        obj.selection("input2").set(second)


def material(name, er, sig, ids=None):
    mat = c.material().create(name, "Common")
    if ids:
        mat.selection().set(ids)
    prop = mat.propertyGroup("def")
    prop.set("relpermittivity", str(er))
    prop.set("relpermeability", "1")
    prop.set("electricconductivity", str(sig))


material("vac", 1, 0)
mesh = c.mesh().create("mesh1")


def build(hmax, hmin, grad, curvature=None):
    g.run()
    tet = mesh.create("tet", "FreeTet")
    size = mesh.feature("size")
    size.set("custom", "on")
    for key, val in zip(["hmax", "hmin", "hgrad"], [hmax, hmin, grad]):
        size.set(key, str(val))
    if curvature:
        size.set("hcurve", str(curvature))
    mesh.run()
    return tet


def local(tet, name, dim, ids, h):
    size = tet.create(name, "Size")
    size.selection().geom("geom1", dim)
    size.selection().set(ids)
    size.set("custom", "on")
    size.set("hmaxactive", True)
    size.set("hmax", str(h))


def entities(kind):
    xyz = np.asarray(mesh.getVertex()).T
    face = np.asarray(mesh.getElem(kind)).T
    labels = np.asarray(mesh.getElemEntity(kind))
    return {int(i): xyz[np.unique(face[labels == i])] for i in np.unique(labels)}


def bc(name, kind, ids):
    f = em.create(name, kind, 2)
    f.selection().set(ids)
    return f


def far_field(study, boundaries, radius, mode=None):
    """Evaluate COMSOL's far field along two meridians and over the sphere."""
    loop = mode is None
    freqs = [2.5, 3, 3.125, 3.5] if loop else [9, 10, 10.18, 11]
    air = [i for i, v in entities("tet").items() if np.isclose(v[:, 0].min(), -radius)]
    assert len(air) == 1
    domain = em.create("ffd", "FarFieldDomain", 3)
    domain.selection().set(air)
    field = domain.feature("ffc1")
    field.selection().set(boundaries)
    if loop:
        # COMSOL calls the y=0 PEC symmetry in H and the z=0 PMC symmetry in E.
        field.set("SymmetryInPlane1", True)
        field.set("SymmetryInPlane2", True)
        field.set("SymmetryType1", "SymmetryInHy")
        field.set("SymmetryType2", "SymmetryInEz")

    angle = np.arange(-180, 181, 3)
    u = np.sin(np.deg2rad(angle))
    z = np.cos(np.deg2rad(angle))
    directions = [np.c_[u, 0 * u, z], np.c_[0 * u, u, z]]
    weights = []
    for n in (16, 24):
        # Gauss-Legendre in cos(theta), uniform in azimuth. Weights sum to one.
        mu, w = np.polynomial.legendre.leggauss(n)
        phi = np.arange(2 * n) * np.pi / n
        r = np.sqrt(1 - mu**2)
        directions.append(
            np.column_stack(
                ((r[:, None] * np.cos(phi)).ravel(), (r[:, None] * np.sin(phi)).ravel(), np.repeat(mu, 2 * n))
            )
        )
        weights.append(np.repeat(w / (4 * n), 2 * n))
    xyz = np.vstack(directions)
    if loop:
        xyz[:, 1:] = abs(xyz[:, 1:])
    # The radial position selects a point in air. normEfar uses its direction.
    coords, index = np.unique(np.round(xyz, 13), axis=0, return_inverse=True)
    step = study.create("freq", "Frequency")
    step.set("punit", "GHz")
    cuts = []
    for ghz in freqs:
        if mode is not None:
            mode.set("modeFreq", f"{ghz}[GHz]")
        step.set("plist", str(ghz))
        study.run()
        f = m.evaluate("freq", dataset=m.datasets()[0])
        np.testing.assert_allclose(f, ghz * 1e9)
        points = m.java.result().numerical().create(f"far{len(cuts)}", "Interp")
        points.set("expr", ["emw.normEfar"])
        points.setInterpolationCoordinates((0.8 * radius * coords.T).copy())
        values = np.asarray(points.getData()).reshape(len(coords))
        intensity = values[index.ravel()] ** 2
        if not np.isfinite(intensity).all() or not intensity.max() > 0:
            raise ValueError("Invalid COMSOL radiation samples")
        xz, yz, coarse, fine_grid = np.split(intensity, np.cumsum([len(x) for x in directions[:-1]]))
        mean = fine_grid @ weights[1]
        error = abs(10 * np.log10((coarse @ weights[0]) / mean))
        print(ghz, "GHz, normalization change (dB)", error)
        if error > 0.01:
            raise ValueError("Increase the angular integration order")
        cuts.append(10 * np.log10(np.stack([xz, yz]) / mean))
    columns = [f"{plane}_{ghz:g}GHz_dBi" for plane in ("xz", "yz") for ghz in freqs]
    table = np.concatenate(np.stack(cuts, axis=1), axis=0).T
    np.savetxt(
        out,
        np.column_stack((angle, table)),
        delimiter=",",
        header="angle_deg," + ",".join(columns),
        comments="",
        fmt="%.10g",
    )


def sweep(study, freqs):
    freq = study.create("freq", "Frequency")
    freq.set("punit", "Hz")
    freq.set("plist", " ".join(str(round(f * 1e9)) for f in freqs))
    print("Solving", freqs, len(mesh.getElemEntity("tet")), "tets")
    study.run()
    print(m.problems())


if args.antenna == "loop_antenna":
    k = 1.104
    R, a, h, r = 15 * k, 1.25 * k, 1.5 * k, 0.30 * k
    x = (R**2 - h**2) ** 0.5

    L = 68.0
    g.create("air", "Sphere").set("r", L)
    block("quarter", [-75, 0, 0], [150, 75, 75])
    op("sector", "Intersection", ["air", "quarter"])
    t = g.create("ring", "Torus")
    t.set("rmaj", R)
    t.set("rmin", a)
    block("cut", [0, -h, -3], [22, 2 * h, 6])
    op("metal", "Difference", ["ring"], ["cut"])
    op("space", "Difference", ["sector"], ["metal"])
    feed = g.create("feed", "Cylinder")
    feed.set("r", r)
    feed.set("h", h)
    feed.set("axis", [0.0, 1.0, 0.0])
    feed.set("pos", [x, 0.0, 0.0])
    block("half", [x - 1, 0, 0], [2, 3, 1])
    op("source", "Intersection", ["feed", "half"])
    tet = build(9 if fine else 12, 0.04, 1.5)
    faces = entities("tri")
    pmc = []
    sbc = []
    pec = []
    for i, v in faces.items():
        if np.allclose(v[:, 2], 0):
            pmc.append(i)
        elif np.allclose(np.linalg.norm(v, axis=1), L):
            sbc.append(i)
        elif not np.allclose(v[:, 1], 0) and np.ptp(v[:, 0]) > 0.7:
            pec.append(i)
    ids = [i for i, v in entities("tet").items() if np.allclose(v.max(0), [x + r, h, r])]

    assert pmc and sbc and pec and len(ids) == 1
    bc("pmc", "PerfectMagneticConductor", pmc)
    bc("sbc", "Scattering", sbc).set("Order", "SecondOrder")
    j = em.create("j", "ExternalCurrentDensity", 3)
    j.selection().set(ids)
    j.set("Je", ["0", f"1[A]/(pi*({r}[mm])^2)", "0"])
    for name, kind in [("av", "Average"), ("vol", "Integration")]:
        sel = c.cpl().create(name, kind).selection()
        sel.geom("geom1", 3)
        sel.set(ids)
    local(tet, "wire", 2, pec, 1.05 if fine else 1.7)
    local(tet, "gap", 3, ids, 0.15 if fine else 0.21)
    mesh.run()
    st = m.java.study().create("std")
    if args.far_field:
        far_field(st, sbc, L)
        raise SystemExit(0)
    fs = np.linspace(2, 4.25, 37)
    sweep(st, fs)
    f, V, vol = np.atleast_2d(m.evaluate(["freq", f"-{2*h}[mm]*av(emw.Ey)", "vol(1)"])).reshape(-1, 3).T
    I = 2 * vol.real / (h * np.pi * r * r * 1e-9)
    print("current", I)
    np.testing.assert_allclose(I, 1, atol=0.003)
    z = V / I
    s = (z - 50) / (z + 50)
    print(f, z, 20 * np.log10(abs(s)))
    np.savetxt(
        out,
        np.c_[f.real, z.real, z.imag, s.real, s.imag],
        delimiter=",",
        header="frequency_hz,R_ohm,X_ohm,S11_real,S11_imag",
        comments="",
    )

else:
    k = 0.82
    extension = 6 if args.long_taper else 0
    taper_start = -12 - extension
    feed = taper_start - 5
    L = 24.0 + extension * k
    h = 1.6 * k
    x0 = feed * k
    g.create("air", "Sphere").set("r", L)

    def box(name, pos, size):
        block(name, np.multiply(k, pos), np.multiply(k, size))

    # PEC-backed numeric aperture
    box("back", [feed - 0.5, -6, 0], [0.5, 12, 6])
    box("board", [feed, -6.5, 0], [12.5 - feed, 13, 1.6])
    vias = [(x, y) for x in range(-5, 12, 2) for y in (-5, 5)] + [(11, y) for y in range(-3, 4, 2)]
    names = []
    for i, (x, y) in enumerate(vias):
        name = "via" + str(i)
        names.append(name)
        post = g.create(name, "Cylinder")
        post.set("pos", [x * k, y * k, 0.0])
        post.set("r", 0.6 * k)
        post.set("h", h)
    op("full", "Union", ["air", "board"])
    op("space", "Difference", ["full"], ["back"] + names)
    wp = g.create("top", "WorkPlane")
    wp.set("quickplane", "xy")
    wp.set("quickz", h)
    wg = wp.geom()

    def poly(name, points):
        p = wg.create(name, "Polygon")
        p.set("source", "table")
        p.set("table", (k * np.array(points)).tolist())

    poly(
        "lid",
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
        ],
    )
    poly("slot", [(1, 1.3), (10, 1.3), (10, 2.3), (1, 2.3)])
    diff = wg.create("d", "Difference")
    diff.selection("input").set(["lid"])
    diff.selection("input2").set(["slot"])
    # Remove top caps over excluded via interiors
    for i, (x, y) in enumerate(vias):
        disk = wg.create(names[i], "Circle")
        disk.set("pos", [x * k, y * k])
        disk.set("r", 0.6 * k)
    d = wg.create("trim", "Difference")
    d.selection("input").set(["d"])
    d.selection("input2").set(names)
    tet = build(4.1, 0.04, 1.5, 0.4) if fine else build(4.8, 0.045, 1.55, 0.65)
    faces = entities("tri")
    sbc = []
    port = []
    metal = []
    board = []
    for i, v in entities("tet").items():

        if np.allclose(v.max(0), [12.5 * k, 6.5 * k, h]):
            board.append(i)
    # Match the aperture, ground and full-width slotted lid. The slot
    # and exposed substrate remain dielectric interfaces.
    for i, v in faces.items():
        lo, hi = v.min(0) / k, v.max(0) / k
        if np.allclose(np.linalg.norm(v, axis=1), L):
            sbc.append(i)
        elif (
            np.allclose(v[:, 0], x0) and lo[1] >= -6.00001 and hi[1] <= 6.00001 and lo[2] >= -1e-6 and hi[2] <= 6.00001
        ):
            port.append(i)
        elif np.allclose(v[:, 2], 0) or (
            np.allclose(v[:, 2], h) and lo[0] >= feed - 0.0001 and hi[1] - lo[1] > 12.999 and hi[0] - lo[0] > 9.1
        ):
            metal.append(i)
    assert len(board) == 1 and len(port) >= 2 and len(metal) >= 2 and sbc
    material("fr4", 4.3, 2 * np.pi * 1e10 * 8.8541878128e-12 * 4.3 * 0.02, board)
    bc("sbc", "Scattering", sbc).set("Order", "SecondOrder")
    bc("pec", "PerfectElectricConductor", metal)
    p = bc("port1", "Port", port)
    p.set("PortType", "Numeric")
    p.set("PortExcitation", "on")
    local(tet, "substrate", 3, board, 0.86 if fine else 1.15)
    local(tet, "input", 2, port, 0.46 if fine else 0.62)
    mesh.run()
    std = m.java.study().create("std")
    b = std.create("bma", "BoundaryModeAnalysis")
    b.set("PortName", "1")
    b.set("shift", "1.87")

    if args.far_field:
        far_field(std, sbc, L, b)
    elif args.adaptive:
        F = 10.18
        b.set("modeFreq", f"{F}[GHz]")
        freq = std.create("freq", "FrequencyDomainRFAdaptiveMesh")
        freq.set("plist", f"{F}[GHz]")
        freq.set("meshRefinementType", "pcb")
        freq.set("maxAdaptationNumber", "3")
        freq.set("enforceLinearElement", False)
        freq.set("goalorientedterminationtolerance", ["0.001"])
        std.run()
        # Recompute the port mode on each retained mesh before solving for S11.
        tags = list(c.mesh().tags())[1:]
        if len(tags) < 2:
            raise RuntimeError("COMSOL retained fewer than two adapted meshes")
        samples = [10, 10.16, 10.17, 10.18, 10.19, 10.2]
        results = []
        for i, tag in enumerate(tags[-2:]):
            print(tag, len(c.mesh(tag).getElemEntity("tet")), "tetrahedra")
            st = m.java.study().create("check" + str(i))
            bm = st.create("bma", "BoundaryModeAnalysis")
            bm.set("PortName", "1")
            bm.set("shift", "1.87")
            ff = st.create("freq", "Frequency")
            for step in (bm, ff):
                step.mesh("geom1", tag)
            values = []
            for hz in samples:
                bm.set("modeFreq", f"{hz}[GHz]")
                ff.set("plist", f"{hz}[GHz]")
                st.run()
                f, s11 = m.evaluate(["freq", "emw.S11"], dataset=m.datasets()[-2])
                assert abs(f - hz * 1e9) < 1
                values.append(s11)
            results.append(np.array(values))
        a, b = results
        np.savetxt(
            out,
            np.c_[
                samples,
                a.real,
                a.imag,
                b.real,
                b.imag,
                20 * np.log10(abs(a)),
                20 * np.log10(abs(b)),
                100 * abs((a - b) / b),
            ],
            delimiter=",",
            header="GHz,S11_pass2_real,S11_pass2_imag,S11_pass3_real,S11_pass3_imag,dB_pass2,dB_pass3,relative_complex_change_percent",
            comments="",
        )
    else:
        freq = std.create("freq", "Frequency")
        freq.set("punit", "Hz")
        grid = sorted(
            {round(8 + 0.2 * i, 2) for i in range(21)}
            | {round(10 + 0.02 * i, 2) for i in range(1, 16)}
            | {9.7, 9.9, 9.95, 10.35, 10.5}
            | ({round(9.5 + 0.02 * i, 2) for i in range(56)} if args.long_taper else set())
        )
        with out.open("x") as stream:
            print("frequency_hz,S11_real,S11_imag,neff_real,neff_imag", file=stream)
            for F in grid:
                b.set("modeFreq", f"{F}[GHz]")
                freq.set("plist", str(round(F * 1e9)))
                std.run()
                f, s11, n = m.evaluate(["freq", "emw.S11", "emw.neff_1"], dataset=m.datasets()[0])
                assert abs(f - F * 1e9) < 1
                print(f.real, s11.real, s11.imag, n.real, n.imag, sep=",", file=stream, flush=True)
