"""Full-step transient dielectric tests with a homogeneous box and an all-Yee reference.

Compare exterior electric-field perturbations at fixed positions on six sides.
This finite object has edges and corners. Its residual is not a planar reflection.
The optional dielectric exterior runs use the original Stage B research solver.
"""

import argparse
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import h5py
import numpy as np
from scipy.constants import c

import gprMax as g
from gprMax.dgtd.matching import SPATIAL
from . import runtime_probe, sweep

DX = runtime_probe.DX
MID = 22
CPW = np.array([10, 8, 6])
ANGLES = {
    "axis90": ((1, 0, 0), 90),
    "face90": ((1, 1, 0), 90),
    "body0": ((1, 1, 1), 0),
    "body90": ((1, 1, 1), 90),
}
RX = MID + np.array(
    [np.roll((s, u, v), k) for k, s, u, v in product(range(3), (-5, 5), (-3, 0, 3), (-3, 0, 3))]
)


def read(path, er, method, order=3, rows=SPATIAL, cubes=4):
    freq = c / (DX * CPW * np.sqrt(er))
    with h5py.File(path) as h:
        dt = float(h.attrs["dt"])
        steps = int(h.attrs["Iterations"])
        np.testing.assert_allclose(c * dt / DX, 1 / np.sqrt(3), rtol=1e-10)
        if steps != round(180 * np.sqrt(er)) or len(h["rxs"]) != len(RX):
            raise ValueError("Record length or probe count changed")
        traces = []
        for i, pos in enumerate(RX):
            rx = h[f"rxs/rx{i + 1}"]
            np.testing.assert_allclose(rx.attrs["Position"], pos * DX, rtol=0, atol=1e-13)
            traces.append([rx[k][:] for k in ("Ex", "Ey", "Ez")])
        info = dict(dt=dt, steps=steps, local_courant=c * dt / (DX * np.sqrt(er)))
        if method != "yee":
            a = h["dgtd"].attrs
            if (
                a["interface_matching"] != method
                or a["order"] != order
                or a["tetrahedra"] != 6 * cubes**3
            ):
                raise ValueError("Unexpected DG discretization")
            if method == "spatial-only":
                np.testing.assert_array_equal(h["dgtd/yee_storage/rows"][:], rows)
                np.testing.assert_allclose(
                    a["interface_host_step"], info["local_courant"], rtol=1e-10
                )
            info.update(
                mesh=a["mesh_sha256"],
                n=2 * int(a["substeps_per_half_step"]),
                alpha=float(a["exchange_filter_s2"]) * (c / DX) ** 2 / er,
            )
        elif "dgtd" in h:
            raise ValueError("DG region in all-Yee control")
    x = np.array(traces)
    if x.shape != (len(RX), 3, steps) or not np.isfinite(x).all():
        raise ArithmeticError("Invalid trace")
    basis = np.exp(-2j * np.pi * freq[:, None] * dt * np.arange(steps))
    return info, dt * (basis @ x.reshape(-1, steps).T)


def run(folder, er, direction, method, *, size=2, order=3, rows=SPATIAL, gpu=None, cubes=4):
    folder.mkdir()
    vec, psi = ANGLES[direction]
    name = f"medium{er}"
    # Keep the weak upper tail of the Ricker spectrum inside the source resolution check.
    f0 = c / (DX * 11 * np.sqrt(er))

    def point(k):
        return (k * DX,) * 3

    scene = g.Scene()
    for obj in (
        g.Domain(p1=point(2 * MID)),
        g.Discretisation(p1=point(1)),
        g.TimeWindow(iterations=round(180 * np.sqrt(er))),
        g.TimeStepStabilityFactor(f=1),
        g.OMPThreads(n=2),
        g.PMLThickness(thickness=8),
        g.Material(id=name, er=er, mr=1, se=0, sm=0),
        g.Box(p1=point(0), p2=point(2 * MID), material_id=name),
        g.Waveform(wave_type="ricker", amp=1, freq=f0, id="pulse"),
    ):
        scene.add(obj)
    params = dict(p1=point(MID - 9), p2=point(MID + 9), psi=psi, waveform_id="pulse")
    if direction.startswith("axis"):
        # The axial auxiliary line samples materials directly from the host.
        scene.add(g.DiscretePlaneWaveAxial(axis="x", **params))
    else:
        scene.add(g.DiscretePlaneWaveVector(m_vec=vec, material_id=name, **params))
    for i, pos in enumerate(RX):
        scene.add(g.Rx(id=f"r{i}", p1=tuple(DX * pos), outputs=("Ex", "Ey", "Ez")))
    if method != "yee":
        box = g.SubGridDGTD(
            point(MID - size // 2), point(MID + size // 2), interface_matching=method
        )
        box.add(g.DGTDMesh("coarser", max_frequency=f0))
        box.add(g.DGTDSolver(field_order=order, time_integrator="verlet"))
        scene.add(box)
    data = runtime_probe.mesh(cubes, 1)
    data["vertices"] = (MID - size // 2) * DX + size * (data["vertices"] - 3 * DX)
    data["tet_names"] = np.array([name])
    with patch("gprMax.dgtd.runtime.read_mesh", return_value=data):
        g.run(
            scenes=[scene],
            outputfile=folder / "run",
            cpu_precision="double",
            gpu_precision="double",
            gpu=None if gpu is None else [gpu],
            hide_progress_bars=True,
        )
    path = folder / "run.h5"
    info, phasors = read(
        path, er, "spatial-only" if method == "auto" else method, order, rows, cubes
    )
    info.update(sha256=sweep.digest(path), er=er, direction=direction, method=method)
    return info, phasors


def residual(fields, uniform):
    power = np.sum(abs(uniform) ** 2, axis=1)
    valid = (power > 0) & (power >= 1e-4 * power.max())
    if not valid.all() or not np.isfinite(fields).all() or not np.isfinite(power).all():
        raise ArithmeticError("Invalid incident field or weak spectrum")
    return np.linalg.norm(fields - uniform, axis=1) / np.sqrt(power), power, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--er",
        nargs="+",
        type=int,
        choices=(1, 4, 9),
        default=[1],
        help="Exterior permittivity. The 4 and 9 diagnostics require the pre-restriction Stage B solver.",
    )
    parser.add_argument("--directions", nargs="+", choices=ANGLES, default=list(ANGLES))
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=False)
    jobs = {
        f"er{e}-{d}-{p}": (e, d, p)
        for e, d, p in product(args.er, args.directions, ("yee", "none", "spatial-only"))
    }
    sources = [Path(__file__), Path(runtime_probe.__file__), sweep.REPO / "gprMax/dgtd/matching.py"]
    meta = dict(
        status="running",
        start=time.time(),
        jobs=jobs,
        completed={},
        failed={},
        argv=sys.argv,
        pid=os.getpid(),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sources={p.relative_to(sweep.REPO).as_posix(): sweep.digest(p) for p in sources},
    )
    path = args.dest / "manifest.json"
    sweep.write_json(path, meta)
    for key, (er, direction, p) in jobs.items():
        try:
            info, fields = run(args.dest / key, er, direction, p)
            if p == "yee":
                uniform = fields
            if p == "spatial-only":
                ctrl = meta["completed"][f"er{er}-{direction}-none"]
                if any(info[k] != ctrl[k] for k in ("mesh", "dt", "n")):
                    raise ValueError("Unpaired box")
            error, power, valid = residual(fields, uniform)
            info.update(error=error.tolist(), power=power.tolist(), valid=valid.tolist())
            meta["completed"][key] = info
            print(key, info.get("n"), error, flush=True)
        except Exception:
            meta["failed"][key] = traceback.format_exc()
            print(key, meta["failed"][key], flush=True)
            break
        finally:
            sweep.write_json(path, meta)
    meta.update(status="failed" if meta["failed"] else "complete", end=time.time())
    sweep.write_json(path, meta)
    return int(bool(meta["failed"]))


if __name__ == "__main__":
    sys.exit(main())
