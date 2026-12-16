"""Full-Courant transient box and sphere measurements with a frozen paired mesh."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
import resource
from time import perf_counter
from unittest.mock import patch

import h5py
import numpy as np
from scipy.constants import c

import gprMax as g
from gprMax.dgtd import INTERFACE_MATCHING
from gprMax.dgtd.plane_wave import wave_axes
from gprMax.solvers import Solver
from testing.dgtd.pec_sphere.sampling import ANGLE, FREQ, RADIUS
from testing.validation.mie_pec import pec_sphere_bistatic_rcs
from .sweep import REPO, digest, write_json

VECTORS = dict(axial=(1, 0, 0), face=(1, 1, 0), body=(1, 1, 1))
CUTS = ("perpendicular", "parallel")
GRADED = REPO / "testing/dgtd/subgrid_stability/graded.geo"


@dataclass(frozen=True)
class Case:
    target: str = "empty"
    direction: str = "axial"
    psi: int = 90
    half: int = 5
    shift: int = 0
    mesh: str = "standard"
    band: str = "coarse"
    record: int = 1
    pml: int = 8
    quadrature: int = 12
    order: int = 2

    @property
    def stock(self):
        return self.band == "stock"

    @property
    def spacing(self):
        return 0.0025 if self.stock else 0.005

    @property
    def freq(self):
        return FREQ if self.stock else c / (np.array([10, 8, 6]) * self.spacing)

    @property
    def center(self):
        return 24 if self.stock else 32

    @property
    def duration(self):
        return (1.6e-9 if self.stock else 3.2e-9) * self.record

    def bounds(self):
        center = np.full(3, self.center) + [self.shift, 0, 0]
        return [tuple((center + s * self.half) * self.spacing) for s in (-1, 1)]

    def validate(self):
        if self.stock and (self.half != 8 or self.pml != 6):
            raise ValueError("Use the stock 8-cell half-width and 6-cell PML")
        if self.target != "empty" and (self.half * self.spacing <= RADIUS or self.shift):
            raise ValueError("Both sphere controls need a centered, enclosed sphere")
        if self.mesh == "graded" and self.target != "empty":
            raise ValueError("The graded mesh represents a vacuum box")
        tf, surface = (14, 16) if self.stock else (11, 15)
        if self.half + abs(self.shift) + 3 >= tf or surface + self.pml >= self.center:
            raise ValueError("Insufficient clearance for the interface or NTFF surface")


def angles(case, wave):
    """Both principal cuts and a full-sphere Gauss-Legendre x azimuth quadrature."""
    direction, electric = wave_axes(wave)
    beta = np.deg2rad(ANGLE)[:, None]
    cuts = np.vstack(
        [
            np.cos(beta) * direction + np.sin(beta) * a
            for a in (np.cross(electric, direction), electric)
        ]
    )
    n = case.quadrature
    z, w = np.polynomial.legendre.leggauss(n)
    z = np.repeat(z, 2 * n)
    phi = np.tile(np.arange(2 * n) * np.pi / n, n)
    r = np.sqrt(1 - z * z)
    sphere = np.column_stack((r * np.cos(phi), r * np.sin(phi), z))
    return np.vstack((cuts, sphere)), np.repeat(w, 2 * n) * (np.pi / n)


def probe_indices(case):
    """Fixed Yee samples on all six interior TF/SF-side observation planes."""
    offset = 13 if case.stock else 10
    return (
        np.array(
            [
                np.roll((s * offset, u, v), axis)
                for axis in range(3)
                for s in (-1, 1)
                for u in range(-4, 5, 2)
                for v in range(-4, 5, 2)
            ]
        )
        + case.center
    )


def build(case, method, *, pilot=False, dg_courant=None):
    case.validate()
    dx, mid = case.spacing, case.center
    tf, surf = (14, 16) if case.stock else (11, 15)

    def point(i):
        return (float(i * dx),) * 3

    scene = g.Scene()
    scene.add(g.Domain(p1=point(2 * mid)))
    scene.add(g.Discretisation(p1=point(1)))
    scene.add(g.TimeWindow(time=case.duration))
    scene.add(g.TimeStepStabilityFactor(f=1))
    scene.add(g.OMPThreads(n=4))
    scene.add(g.PMLThickness(thickness=case.pml))
    scene.add(
        g.Waveform(wave_type="ricker", amp=1, freq=3.5e9 if case.stock else 7.5e9, id="pulse")
    )
    source = dict(p1=point(mid - tf), p2=point(mid + tf), psi=case.psi, waveform_id="pulse")
    if case.direction == "axial":
        wave = g.DiscretePlaneWaveAxial(axis="x", **source)
    else:
        wave = g.DiscretePlaneWaveVector(m_vec=VECTORS[case.direction], **source)
    scene.add(wave)
    scene.add(
        g.NTFFSurface(p1=point(mid - surf), p2=point(mid + surf), origin=point(mid), id="box")
    )
    scene.add(
        g.KSIRFrequencyTransform(
            "box", "band", case.freq, save_surface_dft=False, plane_wave_index=0
        )
    )
    directions, weights = angles(case, wave)
    scene.add(
        g.KSIRFarField(
            theta=np.rad2deg(np.arccos(np.clip(directions[:, 2], -1, 1))),
            phi=np.rad2deg(np.arctan2(directions[:, 1], directions[:, 0])) % 360,
            transform_id="band",
            id="cuts",
            outputs=("Etheta", "Ephi", "rcs"),
        )
    )
    for i, xyz in enumerate(probe_indices(case)):
        scene.add(g.Rx(id=f"plane{i}", p1=tuple(dx * xyz), outputs=("Ex", "Ey", "Ez")))
    if method != "yee":
        lo, hi = case.bounds()
        region = g.SubGridDGTD(lo, hi, id="sphere", interface_matching=method)
        if case.target != "empty":
            material = "pec" if case.target == "pec" else "free_space"
            region.add(g.Sphere(p1=point(mid), r=RADIUS, material_id=material))
        if case.mesh == "graded":
            region.add(g.GmshGeometry(GRADED, length_scale=case.half * dx / 3, origin=lo))
            region.add(g.DGTDMesh(preset=None))
        else:
            region.add(
                g.DGTDMesh(
                    preset="coarser",
                    max_frequency=6e9 if case.stock else 11e9,
                    max_size=0.008,
                    boundary_size=0.004 if case.stock else 0.005,
                    match_yee=case.mesh == "aligned",
                )
            )
        refinement = (
            g.DGTDMeshRefinement(pilot_duration=0.8e-9, fraction=0.03, max_work_ratio=3)
            if pilot
            else False
        )
        region.add(
            g.DGTDSolver(
                field_order=case.order,
                time_integrator="verlet",
                mesh_refinement=refinement,
                courant=dg_courant,
            )
        )
        scene.add(region)
    return scene, directions, weights, wave_axes(wave)


def reference(case):
    return np.array(
        [
            [pec_sphere_bistatic_rcs(f, RADIUS, np.deg2rad(ANGLE), polarisation=p) for p in CUTS]
            for f in case.freq
        ]
    )


def rms_error(rcs, theory):
    """Linear cross-section error over angles, normalized once per cut."""
    return np.linalg.norm(rcs - theory, axis=-1) / np.linalg.norm(theory, axis=-1)


def read_result(case, filename, directions, incident, method):
    """Validate normalization, layout, metadata, cut directions and receiver completeness."""
    with h5py.File(filename) as h:
        dt, steps = float(h.attrs["dt"]), int(h.attrs["Iterations"])
        np.testing.assert_allclose(dt, case.spacing / (c * np.sqrt(3)), rtol=1e-8, atol=0)
        if steps < case.duration / dt - 1:
            raise ValueError("Short record")
        band = h["ntff/box/frequency/band"]
        np.testing.assert_allclose(band["frequencies"][:], case.freq, rtol=1e-12)
        group = band["far_field/cuts"]
        np.testing.assert_allclose(group["directions"][:], directions, atol=2e-13)
        far = np.stack([group["fields/" + k][:] for k in ("Etheta", "Ephi")], axis=-1)
        rcs = group["fields/rcs"][:]
        rx = h["rxs"]
        xyz = probe_indices(case)
        if len(rx) != len(xyz):
            raise ValueError("Incomplete receiver array")
        probes = []
        for i, p in enumerate(xyz):
            r = rx[f"rx{i + 1}"]
            np.testing.assert_allclose(r.attrs["Position"], p * case.spacing, atol=1e-13)
            probes.append([r[k][:] for k in ("Ex", "Ey", "Ez")])
        probes = np.array(probes)
        if method != "yee":
            a = h["dgtd"].attrs
            if a["interface_matching"] != method or a["order"] != case.order:
                raise ValueError("Incorrect interface or DG order")
            np.testing.assert_allclose(
                a["dt"] * 2 * a["substeps_per_half_step"], dt, rtol=1e-14, atol=0
            )
    if probes.shape != (len(xyz), 3, steps) or far.shape != (len(case.freq), len(directions), 2):
        raise ValueError("Incomplete fields")
    if not all(np.isfinite(a).all() for a in (probes, rcs, far, incident)) or np.min(rcs) < 0:
        raise ValueError("Invalid fields or RCS")
    power = np.sum(abs(incident) ** 2, axis=1)
    mask = (power > 0) & (power >= 1e-4 * power.max())
    if not mask.all():
        raise ArithmeticError(f"Incident spectrum below -40 dB {power}")
    np.testing.assert_allclose(
        rcs, 4 * np.pi * np.sum(abs(far) ** 2, axis=-1) / power[:, None], rtol=2e-12, atol=1e-30
    )
    basis = np.exp(-2j * np.pi * case.freq[:, None] * dt * np.arange(steps))
    phasors = (basis @ probes.reshape(-1, steps).T).reshape(len(case.freq), -1, 3) * dt
    return dict(
        freq=case.freq,
        probes=phasors,
        positions=xyz,
        dt=dt,
        steps=steps,
        far=far,
        directions=directions,
        rcs=rcs,
        incident=incident,
        incident_power=power,
        valid=mask,
        mie=reference(case),
    )


def measure(case, method, root, mesh_path, gpu, *, dg_courant=None):
    root.mkdir(parents=True, exist_ok=False)
    pilot = case.mesh == "pilot" and method != "yee" and not mesh_path.exists()
    reuse = method != "yee" and mesh_path.exists()
    scene, directions, weights, axes = build(case, method, pilot=pilot, dg_courant=dg_courant)
    info = dict(
        case=asdict(case),
        method=method,
        backend="cpu" if gpu is None else "cuda",
        frozen_mesh=reuse,
        pilot=pilot,
        mesh_file=str(mesh_path) if method != "yee" else None,
    )
    original = Solver._solve

    def measured(solver, iterator):
        grid = solver.updates.grid
        if hasattr(grid, "dgtd_pilot_targets"):
            return original(solver, iterator)
        if solver.dgtd is not None:
            geom = grid.dgtd_geometry
            op, meta = geom.op, geom.metadata
            info.update(
                mesh=op.mesh_hash,
                tets=int(op.k),
                n=2 * solver.dgtd.steps,
                min_edge_m=float(
                    min(
                        np.linalg.norm(op.xyz[:, i] - op.xyz[:, j], axis=1).min()
                        for i, j in combinations(range(4), 2)
                    )
                ),
                fine_dt=solver.dgtd.dt,
                corrected_e=int(meta.get("interface_corrected_e", 0)),
                corrected_h=int(meta.get("interface_corrected_h", 0)),
            )
            if pilot:
                report = geom.mesh["refinement"]
                info.update(
                    base_mesh=report["base_mesh_sha256"],
                    base_tets=int(report["base_tetrahedra"]),
                    accepted=bool(report["passes"][-1]["accepted"]),
                )
                if not info["accepted"] or info["mesh"] == info["base_mesh"]:
                    raise ValueError("The pilot did not select a refined mesh")
            if not reuse:
                mesh_path.parent.mkdir(parents=True, exist_ok=True)
                with mesh_path.open("xb") as out:
                    # The pilot report lives in run.h5. Keep the mesh file pickle-free.
                    np.savez_compressed(
                        out, **{k: v for k, v in geom.mesh.items() if k != "refinement"}
                    )
            info["mesh_file_sha256"] = digest(mesh_path)
        if gpu is not None:
            solver.updates.drv.Context.synchronize()
        tic = perf_counter()
        info["setup_s"] = tic - start
        original(solver, iterator)
        if gpu is not None:
            solver.updates.drv.Context.synchronize()
            info["device_used_bytes"] = int(solver.memused)
        info.update(loop_s=perf_counter() - tic, solve_s=float(solver.solvetime))
        incident.append(grid.ntff_monitors[0].result.incident_electric.copy())

    def frozen(*args, **kwargs):
        with np.load(mesh_path, allow_pickle=False) as raw:
            mesh = {k: raw[k] for k in raw.files if k != "refinement"}
        lo, hi = case.bounds()
        points = mesh["vertices"]
        lower = points.min(axis=0)
        np.testing.assert_allclose(
            points.max(axis=0) - lower, np.subtract(hi, lo), atol=1e-14, rtol=0
        )
        if case.shift:
            # Use the center run's connectivity and move every vertex together.
            points += np.subtract(lo, lower)
        else:
            np.testing.assert_allclose(lower, lo, atol=1e-14, rtol=0)
        return mesh

    incident = []
    prefix = root / "run"
    context = patch("gprMax.dgtd.runtime.read_mesh", frozen) if reuse else nullcontext()
    with context, patch.object(Solver, "_solve", measured):
        start = perf_counter()
        # The coarse test deliberately drives six cells per wavelength at its top DFT bin.
        g.run(
            scenes=[scene],
            outputfile=prefix,
            cpu_precision="double",
            gpu_precision="double",
            allow_underresolved=not case.stock,
            hide_progress_bars=True,
            **({} if gpu is None else dict(gpu=[gpu])),
        )
        info["wall_s"] = perf_counter() - start
    info["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    np.save(root / "incident.npy", incident[0])
    data = read_result(case, prefix.with_suffix(".h5"), directions, incident[0], method)
    data.update(weights=weights, axes=np.stack(axes))
    np.savez_compressed(root / "fields.npz", **data)
    cuts = data["rcs"][:, : 2 * len(ANGLE)].reshape(data["mie"].shape)
    total = (data["rcs"][:, 2 * len(ANGLE) :] @ weights) / (4 * np.pi)
    info.update(
        steps=data["steps"],
        dt=data["dt"],
        valid=data["valid"].tolist(),
        incident_power=data["incident_power"].tolist(),
        total_m2=total.tolist(),
        frequencies_hz=case.freq.tolist(),
        rms=rms_error(cuts, data["mie"]).tolist() if case.target == "pec" else None,
        sha256={f: digest(root / f) for f in ("run.h5", "fields.npz", "incident.npy")},
    )
    write_json(root / "result.json", info)
    print(
        method,
        "steps",
        info["steps"],
        "n",
        info.get("n"),
        "scattering m²",
        total,
        "RMS",
        info["rms"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=("yee", *INTERFACE_MATCHING), required=True)
    parser.add_argument("--mesh-path", type=Path)
    parser.add_argument("--gpu", type=int)
    for key, value in asdict(Case()).items():
        options = dict(
            target=["empty", "pec", "ghost"],
            direction=list(VECTORS),
            mesh=["standard", "graded", "aligned", "pilot"],
            band=["stock", "coarse"],
        )
        parser.add_argument("--" + key, type=type(value), default=value, choices=options.get(key))
    args = vars(parser.parse_args())
    root, method, gpu = args.pop("output"), args.pop("method"), args.pop("gpu")
    mesh_path = args.pop("mesh_path") or root / "mesh.npz"
    measure(Case(**args), method, root, mesh_path, gpu)


if __name__ == "__main__":
    main()
