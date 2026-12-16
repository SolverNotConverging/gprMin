"""Repeat setup and synchronized time-loop measurements in isolated processes."""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import gprMax as g
from gprMax.solvers import Solver
from testing.dgtd.subgrid_stability.run_dgtd import _random_state
from .process_usage import peak_rss_kib
from .sweep import REPO, digest, write_json


@dataclass
class Timing:
    warmup: int
    steps: int
    cells: int
    method: str
    gpu: int | None
    seed: int = 135792


def scene_for(t):
    scene = g.Scene()
    dx = 0.003
    for item in (
        g.Domain(p1=(20 * dx,) * 3),
        g.Discretisation(p1=(dx,) * 3),
        g.TimeStepStabilityFactor(f=1),
        g.OMPThreads(n=1),
        g.PMLThickness(thickness=0),
        g.TimeWindow(iterations=t.warmup + t.steps),
    ):
        scene.add(item)
    lo, hi = [((10 + sign * t.cells // 2) * dx,) * 3 for sign in (-1, 1)]
    box = g.SubGridDGTD(lo, hi, interface_matching=t.method)
    box.add(g.DGTDMesh("coarser", max_frequency=8e9, min_size=dx, max_size=2 * dx))
    box.add(g.DGTDSolver(field_order=2, time_integrator="verlet"))
    scene.add(box)
    return scene


def device_mib(child=None):
    """Read process memory in MiB, or None on drivers that withhold it."""
    query = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
    result = subprocess.check_output(query, text=True)
    values = [
        mem.strip()
        for line in result.splitlines()
        for pid, mem in [line.split(",")]
        if int(pid) == (os.getpid() if child is None else child)
    ]
    if not values or any("N/A" in value or "Not Supported" in value for value in values):
        return None
    return sum(map(float, values))


def cpu_affinity(cpu=None):
    if hasattr(os, "sched_getaffinity"):
        if cpu is not None:
            os.sched_setaffinity(0, {cpu})
        return sorted(os.sched_getaffinity(0))
    import psutil

    proc = psutil.Process()
    if cpu is not None:
        proc.cpu_affinity([cpu])
    return sorted(proc.cpu_affinity())


def sample_peak(process):
    """Sample a dedicated repeat through setup, stepping and shutdown."""
    start = perf_counter()
    samples = []
    while process.poll() is None:
        mib = device_mib(process.pid)
        if mib is not None:
            samples.append((perf_counter() - start, mib))
        try:
            process.wait(timeout=0.05)
        except subprocess.TimeoutExpired:
            pass
    if not process.returncode and not any(value > 0 for _, value in samples):
        raise ValueError("No live CUDA allocation recorded")
    return samples


def measure(t, folder, mesh_path):
    folder.mkdir(parents=True, exist_ok=False)
    scene = scene_for(t)
    data = dict(
        **vars(t),
        backend="CPU" if t.gpu is None else "CUDA",
        cuda_compile_or_cache_s=0.0,
        frozen=mesh_path.exists(),
        cpus=cpu_affinity(),
    )
    if t.gpu is not None:
        import pycuda.compiler

        compile_cuda = pycuda.compiler.compile

        def timed_compile(*args, **kwargs):
            before = perf_counter()
            result = compile_cuda(*args, **kwargs)
            data["cuda_compile_or_cache_s"] += perf_counter() - before
            return result

        compiler = patch("pycuda.compiler.compile", timed_compile)
    else:
        compiler = nullcontext()
    mesh_override = nullcontext()
    if data["frozen"]:
        with np.load(mesh_path, allow_pickle=False) as raw:
            mesh = dict(raw)
        mesh_override = patch("gprMax.dgtd.runtime.read_mesh", return_value=mesh)
    original = Solver._solve

    def measured(solver, iterator):
        up = solver.updates
        grid = up.grid
        geom = grid.dgtd_geometry
        runtime = solver.dgtd
        table = up.bulk_coefficients
        sync = up.drv.Context.synchronize if t.gpu is not None else lambda: None
        sync()
        setup = perf_counter() - start
        data.update(
            setup_s=setup,
            setup_without_compiler_s=setup - data["cuda_compile_or_cache_s"],
            n=2 * runtime.steps,
            host_dt=grid.dt,
            fine_dt=runtime.dt,
            mesh=geom.op.mesh_hash,
            tets=int(geom.op.k),
            corrected_e=int(geom.metadata.get("interface_corrected_e", 0)),
            corrected_h=int(geom.metadata.get("interface_corrected_h", 0)),
            extra_lookup_bytes=0
            if table is grid
            else int(table.ID.nbytes + table.updatecoeffsE.nbytes + table.updatecoeffsH.nbytes),
        )
        if not data["frozen"]:
            with mesh_path.open("xb") as f:
                np.savez_compressed(f, **geom.mesh)
        data["mesh_file_sha256"] = digest(mesh_path)
        _random_state(grid, runtime, SimpleNamespace(op=geom.op), t.seed)

        def sample():
            first = perf_counter()
            for i in iterator:
                if i == t.warmup:
                    sync()
                    data["warmup_s"] = perf_counter() - first
                    if t.gpu is not None:
                        data["device_before_mib"] = device_mib()
                    sync()
                    begin = perf_counter()
                yield i
            sync()
            data["loop_s"] = perf_counter() - begin
            data["step_ms"] = 1e3 * data["loop_s"] / t.steps
            if t.gpu is not None:
                data["device_after_mib"] = device_mib()
                readings = data["device_after_mib"], data["device_before_mib"]
                data["device_resident_mib"] = None if None in readings else max(readings)

        original(solver, sample())
        state = runtime.state.get() if t.gpu is not None else runtime.state
        data["final_norm"] = float(np.linalg.norm(state))
        if not np.isfinite(data["final_norm"]) or data["final_norm"] <= 0:
            raise ArithmeticError("Invalid final state")
        data["done"] = perf_counter()

    with compiler, mesh_override, patch.object(Solver, "_solve", measured):
        start = perf_counter()
        g.run(
            scenes=[scene],
            outputfile=folder / "timed",
            hide_progress_bars=True,
            cpu_precision="double",
            gpu_precision="double",
            gpu=None if t.gpu is None else [t.gpu],
        )
        end = perf_counter()
    data["post_s"] = end - data.pop("done")
    data["wall_s"] = end - start
    data["peak_rss_mib"] = peak_rss_kib() / 1024
    write_json(folder / "timing.json", data)


def repeat(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    jobs = {}
    for cells in args.boxes:
        mesh = root / f"mesh-{cells}.npz"
        if args.mesh_bank:
            mesh.write_bytes((args.mesh_bank / mesh.name).read_bytes())
        for trial in range(args.repeats + 1):
            profiles = ["none", args.matching]
            if trial % 2:
                profiles.reverse()
            for method in profiles:
                key = f"box{cells}-{trial}-{method}"
                cmd = [
                    sys.executable,
                    "-m",
                    "testing.dgtd.interface_matching.cost",
                    str(root / key),
                    "--method",
                    method,
                    "--boxes",
                    str(cells),
                    "--mesh",
                    str(mesh),
                    "--steps",
                    str(args.steps if trial else min(50, args.steps)),
                    "--warmup",
                    str(args.warmup),
                ]
                if args.gpu is not None:
                    cmd.extend(["--gpu", str(args.gpu)])
                if args.cpu is not None:
                    cmd.extend(["--cpu", str(args.cpu)])
                jobs[key] = dict(command=cmd, trial=trial, method=method, cells=cells)
    path = root / "manifest.json"
    data = dict(
        argv=sys.argv,
        jobs=jobs,
        status="running",
        device=os.getenv("CUDA_VISIBLE_DEVICES"),
        source=digest(Path(__file__)),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=REPO).strip(),
        sources={
            path.relative_to(REPO).as_posix(): digest(path)
            for path in (
                Path(__file__),
                Path(__file__).with_name("process_usage.py"),
                REPO / "gprMax/dgtd/matching.py",
                REPO / "gprMax/dgtd/coupling.py",
                REPO / "gprMax/dgtd/yee_storage.py",
            )
        },
        pid=os.getpid(),
        completed={},
        failed={},
    )
    write_json(path, data)
    for key, job in jobs.items():
        with (root / f"{key}.log").open("x") as log:
            with subprocess.Popen(
                job["command"], stdout=log, stderr=subprocess.STDOUT, cwd=REPO
            ) as task:
                job["pid"] = task.pid
                print(key, "pid", task.pid, flush=True)
                write_json(path, data)
                if args.sample_peak:
                    samples = sample_peak(task)
                    np.savetxt(
                        root / f"{key}-memory.csv",
                        samples,
                        delimiter=",",
                        header="elapsed_s,resident_mib",
                        comments="",
                    )
                    job.update(
                        sampled_peak_mib=max(value for _, value in samples),
                        sample_count=len(samples),
                    )
                if task.wait():
                    data["failed"][key] = str(log.name)
                    data["status"] = "failed"
                    write_json(path, data)
                    raise RuntimeError(f"Timing failed {log.name}")
        item = json.loads((root / key / "timing.json").read_text())
        if job["trial"]:
            ref = data["completed"][f"box{job['cells']}-0-none"]
            if not item["frozen"] or any(
                item[k] != ref[k] for k in ("mesh", "mesh_file_sha256", "host_dt", "tets")
            ):
                raise ArithmeticError("Unpaired timing")
        data["completed"][key] = item
        write_json(path, data)
        print(key, item["n"], "substeps,", item["step_ms"], "ms", flush=True)
    data["status"] = "complete"
    write_json(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--gpu", type=int)
    parser.add_argument(
        "--cpu", type=int, help="Optional logical CPU affinity for each local child"
    )
    parser.add_argument("--boxes", nargs="+", type=int, choices=(2, 4), default=[2, 4])
    parser.add_argument("--method", choices=("none", "three-row", "spatial-only"))
    parser.add_argument("--matching", choices=("three-row", "spatial-only"), default="three-row")
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--mesh-bank", type=Path, help="Reuse the meshes of a prior timing batch")
    parser.add_argument(
        "--sample-peak",
        action="store_true",
        help="Run a separate GPU memory trial. Do not use it for timings.",
    )
    args = parser.parse_args()
    if args.sample_peak and (args.gpu is None or args.method):
        parser.error("Memory sampling requires a CUDA batch")
    if min(args.steps, args.warmup, args.repeats) < 1:
        parser.error("Steps, warmup and repeats must be positive")
    if args.method:
        if args.cpu is not None:
            cpu_affinity(args.cpu)
        measure(
            Timing(args.warmup, args.steps, args.boxes[0], args.method, args.gpu),
            args.output,
            args.mesh,
        )
    else:
        repeat(args)


if __name__ == "__main__":
    main()
