"""Fixed physical cavity, compact smooth initial data and a nested refinement sequence.

The exterior probes have an exact uniform-Yee prediction from the sine basis.
Sample both kinds of magnetic flux at a common time, including fast H faces.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
from scipy.constants import c

import gprMax as g
from gprMax import config
from gprMax.solvers import Solver
from testing.dgtd.subgrid_stability.run_dgtd import SubgridEnergy
from . import flux_closure, runtime_probe, sweep, yee_flux

DX = runtime_probe.DX
SIDE = 28
MODE = 3
PROBES = np.array([(x, y) for x in (7, 21) for y in range(11, 18)])


def pulse(x):
    """Coordinates are in units of the coarsest spacing."""
    return np.where((x > 0) & (x < 10), np.sin(np.pi * x / 10) ** 4, 0.0)


def initial(scale):
    x = np.arange(SIDE * scale + 1) / scale
    field = np.outer(pulse(x), np.sin(MODE * np.pi * x / SIDE))
    field[:, -1] = 0
    return field


def reference(scale, steps, dt, *, continuum=False, er=1):
    """Exact discrete sine sum or a converged continuum series at the same physical points."""
    size = 2048 if continuum else SIDE * scale
    index = np.arange(1, size)
    k = np.pi * index / SIDE
    ky = np.pi * MODE / SIDE
    if continuum:
        # sin^4 on [0,10] has an elementary sine transform. Use a stable
        # expression at frequencies that coincide with the cosine terms.
        def integral(q):
            return 50 * q * np.sinc(5 * q / np.pi) ** 2

        def term(a):
            return (integral(k + a) + integral(k - a)) / 2

        coeff = (3 * term(0) - 4 * term(np.pi / 5) + term(2 * np.pi / 5)) / (4 * SIDE)
        phase = c / np.sqrt(er) * dt * np.hypot(k, ky) / DX
    else:
        coeff = 2 / size * (np.sin(np.pi / size * np.outer(index, index)) @ pulse(index / scale))
        s = c / np.sqrt(er) * dt * scale / DX
        phase = 2 * np.arcsin(s * np.hypot(np.sin(k / (2 * scale)), np.sin(ky / (2 * scale))))
    modes = np.sin(np.outer(k, PROBES[:, 0])) * np.sin(ky * PROBES[:, 1])
    return np.cos(np.outer(steps, phase)) @ (coeff[:, None] * modes)


def volume_mesh(scale):
    """Keep one six-tetrahedron cube per host cell as the physical spacing shrinks."""
    data = runtime_probe.mesh(2 * scale, 1)
    data["vertices"] = 13 * DX + 2 * (data["vertices"] - 3 * DX)
    return data


def simulate(folder, scale, method, duration, *, er=1):
    dx = DX / scale
    steps = duration * scale
    scene = g.Scene()
    for obj in (
        g.Domain(p1=(SIDE * DX,) * 3),
        g.Discretisation(p1=(dx,) * 3),
        g.TimeStepStabilityFactor(f=1),
        g.OMPThreads(n=2),
        g.PMLThickness(thickness=0),
        g.TimeWindow(iterations=steps),
        g.Rx(id="check", p1=(21 * DX, 14 * DX, 14 * DX), outputs=("Ez",)),
    ):
        scene.add(obj)
    data = volume_mesh(scale)
    if er != 1:
        scene.add(g.Material(id="exterior", er=er, mr=1, se=0, sm=0))
        scene.add(g.Box(p1=(0.0,) * 3, p2=(SIDE * DX,) * 3, material_id="exterior"))
        data["tet_names"] = np.array(["exterior"])
    if method != "yee":
        region = g.SubGridDGTD((13 * DX,) * 3, (15 * DX,) * 3, interface_matching=method)
        region.add(g.DGTDMesh("coarser", max_frequency=c / (10 * DX * np.sqrt(er))))
        region.add(g.DGTDSolver(field_order=2, time_integrator="verlet"))
        scene.add(region)
    folder.mkdir(exist_ok=False)
    original = Solver._solve
    records, traces = [], []
    info = dict(scale=scale, dx=dx, steps=steps, method=method)

    def measured(solver, iterator):
        grid, dg = solver.updates.grid, solver.dgtd
        np.testing.assert_allclose(c * grid.dt / dx, 1 / np.sqrt(3), rtol=1e-10)
        info.update(dt=grid.dt)
        # E_z is independent of z and supported strictly to the left of the box.
        # Initialize H at -dt/2 so that the centered H at zero vanishes.
        e = initial(scale)
        grid.Ez[:, :, :-1] = e[:, :, None]
        half = grid.dt / (2 * dx * config.m0)
        grid.Hx[:, :-1, :-1] = half * np.diff(e, axis=1)[:, :, None]
        grid.Hy[:-1, :, :-1] = -half * np.diff(e, axis=0)[:, :, None]
        if dg:
            observer = SubgridEnergy(grid, dx)
            if er != 1 and scale == 1:
                from .bounds import slow_curl
                from scipy.sparse.linalg import eigsh

                curl = slow_curl(grid, grid.dgtd_geometry)
                gram = curl.T @ curl
                eig, v = eigsh(
                    gram,
                    k=1,
                    which="LA",
                    tol=1e-10,
                    v0=np.random.default_rng(1).normal(size=gram.shape[0]),
                )
                info.update(slow_squared=eig[0], slow_error=np.linalg.norm(gram @ v - eig * v))
                if eig[0] >= 4:
                    raise ArithmeticError("Unstable assembled stencil")
            link = observer.link
            factor, groups = flux_closure.geometry(link, observer.fractions[1])
            active = np.logical_or.reduce(list(groups.values()))
            info.update(mesh=observer.op.mesh_hash, n=2 * dg.steps, tets=observer.op.k)
            if link.storage is not None:
                assert not np.any(
                    np.asarray([grid.Hx, grid.Hy, grid.Hz]).ravel()[link.storage.h.ids]
                )
        x, y = PROBES.T * scale
        z = 14 * scale

        def observe():
            for i in iterator:
                yield i
                tick = i + 1
                if tick % (2 * scale):
                    continue
                traces.append((grid.Ez[x, y, z - 1] + grid.Ez[x, y, z]) / 2)
                if dg is None:
                    continue
                fields = (grid.Ex, grid.Ey, grid.Ez, grid.Hx, grid.Hy, grid.Hz)
                h = flux_closure.center(fields, factor, half, link.h_ids, dg.boundary_h)
                amp = sum((a * a + b * b) / 2 for a, b in yee_flux.faces(h))
                raw = yee_flux.difference(h)
                corrected = yee_flux.difference(h * factor)
                for name, mask in [*groups.items(), ("exterior", active)]:
                    records.append(
                        dict(
                            tick=tick,
                            region=name,
                            cells=int(mask.sum()),
                            h2=amp[mask].sum(),
                            div2=np.sum(raw[mask] ** 2),
                            weighted2=np.sum(corrected[mask] ** 2),
                        )
                    )

        return original(solver, observe())

    with (
        patch.object(Solver, "_solve", measured),
        patch("gprMax.dgtd.runtime.read_mesh", return_value=data),
    ):
        g.run(
            scenes=[scene],
            outputfile=folder / "run",
            cpu_precision="double",
            hide_progress_bars=True,
        )
    with h5py.File(folder / "run.h5") as output:
        assert output.attrs["Iterations"] == steps
        if method != "yee":
            assert output["dgtd"].attrs["mesh_sha256"] == info["mesh"]
    ticks = np.arange(2 * scale, steps + 1, 2 * scale)
    actual = np.array(traces)
    uniform = reference(scale, ticks, info["dt"], er=er)
    exact = reference(scale, ticks, info["dt"], continuum=True, er=er)
    if actual.shape != uniform.shape or not np.isfinite(actual).all():
        raise ArithmeticError("Incomplete probe history")
    if method == "yee":
        np.testing.assert_allclose(actual, uniform, rtol=0, atol=2e-10)
    np.savez_compressed(
        folder / "probes.npz", ticks=ticks, actual=actual, uniform=uniform, exact=exact
    )
    info.update(
        difference_to_yee=np.linalg.norm(actual - uniform) / np.linalg.norm(uniform),
        error_to_continuum=np.linalg.norm(actual - exact) / np.linalg.norm(exact),
    )
    if records:
        table = pd.DataFrame(records)
        if not np.isfinite(table.select_dtypes("number")).all().all():
            raise ArithmeticError("Invalid divergence history")
        table.to_csv(folder / "flux.csv", index=False)
        for name, group in table.groupby("region"):
            total = group.h2.sum()
            info[name] = np.sqrt(group.div2.sum() / total)
            info[name + "_weighted"] = np.sqrt(group.weighted2.sum() / total)
    info["sha256"] = {f.name: sweep.digest(f) for f in folder.glob("*") if f.is_file()}
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--duration", type=int, default=200, help="Coarse-grid ticks at all levels")
    args = parser.parse_args()
    if min(args.levels) < 1 or args.duration < 2 or args.duration % 2:
        parser.error("Use positive levels and a positive even duration")
    args.dest.mkdir(parents=True, exist_ok=False)
    jobs = {f"x{s}-{p}": (s, p) for s in args.levels for p in ("yee", "none", "spatial-only")}
    manifest = dict(
        pid=os.getpid(),
        argv=sys.argv,
        status="running",
        start=time.time(),
        jobs=jobs,
        completed={},
        failed={},
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sources={
            Path(m).relative_to(sweep.REPO).as_posix(): sweep.digest(Path(m))
            for m in (
                __file__,
                flux_closure.__file__,
                yee_flux.__file__,
                runtime_probe.__file__,
                sweep.REPO / "gprMax/dgtd/matching.py",
                sweep.REPO / "gprMax/dgtd/yee_storage.py",
            )
        },
    )
    path = args.dest / "manifest.json"
    sweep.write_json(path, manifest)
    for key, (s, profile) in jobs.items():
        try:
            item = simulate(args.dest / key, s, profile, args.duration)
            if profile == "spatial-only":
                other = manifest["completed"][f"x{s}-none"]
                assert all(item[k] == other[k] for k in ("mesh", "dt", "n"))
            manifest["completed"][key] = item
        except Exception:
            manifest["failed"][key] = traceback.format_exc()
            print(key, manifest["failed"][key], flush=True)
            break
        finally:
            sweep.write_json(path, manifest)
    manifest.update(end=time.time(), status="failed" if manifest["failed"] else "complete")
    sweep.write_json(path, manifest)
    return int(bool(manifest["failed"]))


if __name__ == "__main__":
    sys.exit(main())
