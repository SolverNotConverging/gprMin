"""Paired finite-box studies. Keep the single-interface data in a separate table."""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

from .scattering import Case, VECTORS, GRADED
from .sweep import REPO, digest, write_json

GROUPS = ("stock", "sphere", "empty", "meshes", "pilot", "record", "pml", "quadrature")
EXTRAS = ("long-record", "stock-record", "refine-sphere", "stock-tail", "coarse-tail", "clearance")


def plan(group):
    if group == "clearance":
        # A 16 mm sphere on the 5 mm host. Hold the exterior, pulse and probes fixed.
        # Include the two illuminations that regressed at the original 9 mm gap.
        for half in (4, 5, 6):
            for direction, psi in (("axial", 90), ("face", 90), ("body", 0)):
                for target in ("pec", "ghost"):
                    yield Case(target=target, direction=direction, psi=psi, half=half)
    elif group in ("stock-tail", "coarse-tail"):
        # Resolve the change in sign on doubling the original stock record.
        # The final window on both grids is 51.2 ns.
        stock = group == "stock-tail"
        for factor in (4, 8, 16, 32) if stock else (8, 16):
            for direction in ("axial",) if stock else ("axial", "face"):
                for target in ("ghost", "pec"):
                    yield Case(
                        target=target,
                        direction=direction,
                        band="stock" if stock else "coarse",
                        half=8 if stock else 5,
                        record=factor,
                        pml=6 if stock else 8,
                    )
    elif group in ("stock", "stock-record"):
        for target in ("ghost", "pec"):
            yield Case(
                target=target,
                band="stock",
                half=8,
                pml=6,
                record=2 if group == "stock-record" else 1,
            )
    elif group == "long-record":
        for direction in ("axial", "face"):
            for pml in (8, 12):
                for target in ("ghost", "pec"):
                    yield Case(target=target, direction=direction, record=4, pml=pml)
    elif group == "refine-sphere":
        for direction, psi in (("axial", 90), ("face", 90), ("face", 0)):
            for target in ("ghost", "pec"):
                yield Case(target=target, direction=direction, psi=psi, mesh="pilot")
    elif group in ("sphere", "record", "pml", "quadrature"):
        for direction in ("axial", "face"):
            for target in ("ghost", "pec"):
                yield Case(
                    target=target,
                    direction=direction,
                    record=2 if group == "record" else 1,
                    pml=12 if group == "pml" else 8,
                    quadrature=18 if group == "quadrature" else 12,
                )
    elif group == "empty":
        for direction in VECTORS:
            for psi in (90, 0):
                for half in (3, 5):
                    for shift in (0, 1):
                        yield Case(direction=direction, psi=psi, half=half, shift=shift)
    elif group in ("meshes", "pilot"):
        for mesh in ("aligned", "graded") if group == "meshes" else ("pilot",):
            for direction in ("axial", "face", "body") if group == "meshes" else ("face",):
                for psi in (90, 0):
                    yield Case(direction=direction, psi=psi, mesh=mesh, half=3)
    else:
        raise ValueError(group)


def label(case):
    return (
        f"{case.band}-{case.target}-{case.mesh}-{case.direction}-p{case.psi}-"
        f"h{case.half}-x{case.shift}-t{case.record}-b{case.pml}-q{case.quadrature}"
    )


def jobs_for(groups, root, gpu, bank=None, *, matching="three-row"):
    jobs = {}
    for group in groups:
        for case in plan(group):
            case.validate()
            controls = []
            if case.target != "pec":
                ref = replace(case, half=8 if case.stock else 5, shift=0, mesh="standard")
                controls.append((ref, "yee"))
            for spec, method in controls + [(case, "none"), (case, matching)]:
                key = label(spec) + "-" + method
                # Each illumination sees the same base volume, including translations.
                mesh = f"{spec.band}-{spec.target}-{spec.mesh}-h{spec.half}"
                if spec.mesh == "pilot":
                    mesh += f"-{spec.direction}-p{spec.psi}"
                path = (bank if bank is not None else root / "meshes") / (mesh + ".npz")
                if bank is not None and method != "yee" and not path.is_file():
                    raise FileNotFoundError(path)
                cmd = [
                    sys.executable,
                    "-m",
                    "testing.dgtd.interface_matching.scattering",
                    str(root / key),
                    "--method",
                    method,
                    "--mesh-path",
                    str(path),
                ]
                for k, v in asdict(spec).items():
                    cmd.extend(["--" + k, str(v)])
                if gpu is not None:
                    cmd.extend(["--gpu", str(gpu)])
                jobs.setdefault(
                    key, dict(group=group, case=asdict(spec), method=method, command=cmd)
                )
    return jobs


def inspect(folder, job, ref=None):
    info = json.loads((folder / "result.json").read_text())
    if info["case"] != job["case"] or info["method"] != job["method"]:
        raise ValueError("Mislabeled run")
    for file, stamp in info["sha256"].items():
        if digest(folder / file) != stamp:
            raise ValueError(f"Checksum failure {file}")
    if info["mesh_file"] and digest(Path(info["mesh_file"])) != info["mesh_file_sha256"]:
        raise ValueError("The frozen tetrahedral mesh changed")
    with np.load(folder / "fields.npz") as fields:
        if not all(np.isfinite(fields[k]).all() for k in fields.files) or not fields["valid"].all():
            raise ValueError("Nonfinite fields or invalid power mask")
        np.testing.assert_allclose(fields["weights"].sum(), 4 * np.pi, rtol=1e-13)
        np.testing.assert_allclose(fields["freq"], Case(**job["case"]).freq)
        if np.any(fields["incident_power"] <= 0) or np.any(fields["rcs"] < 0):
            raise ArithmeticError("Invalid incident flux or scattered power")
    if ref is not None:
        for key in ("mesh", "mesh_file_sha256", "case", "backend", "dt", "steps", "incident_power"):
            if info[key] != ref[key]:
                raise ArithmeticError(f"Unpaired {key}")
        if not info["frozen_mesh"]:
            raise ValueError("Paired run regenerated the mesh")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--groups", nargs="+", choices=GROUPS + EXTRAS, default=list(GROUPS))
    parser.add_argument("--mesh-bank", type=Path, help="Require the exact meshes of another batch")
    parser.add_argument("--matching", choices=("three-row", "spatial-only"), default="three-row")
    args = parser.parse_args()
    root = args.output.resolve()
    bank = args.mesh_bank.resolve() if args.mesh_bank else None
    return run(root, jobs_for(args.groups, root, args.gpu, bank, matching=args.matching))


def run(root, jobs, extra_sources=()):
    """Launch paired jobs in isolated processes and validate each before continuing."""
    root.mkdir(parents=True, exist_ok=False)
    record = root / "manifest.json"
    src = [
        Path(__file__),
        *extra_sources,
        Path(__file__).with_name("scattering.py"),
        Path(__file__).with_name("process_usage.py"),
        GRADED,
        REPO / "testing/validation/mie_pec.py",
        REPO / "testing/dgtd/pec_sphere/sampling.py",
        *(
            REPO / f"gprMax/dgtd/{name}.py"
            for name in ("matching", "yee_storage", "coupling", "runtime")
        ),
        *(
            REPO / f"gprMax/updates/{name}.py"
            for name in ("updates", "cpu_updates", "cuda_updates")
        ),
    ]
    manifest = dict(
        argv=sys.argv,
        pid=os.getpid(),
        status="running",
        start=time.time(),
        jobs=jobs,
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sources={str(p.relative_to(REPO)): digest(p) for p in src},
        completed={},
        failed={},
        device=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    write_json(record, manifest)
    for key, job in jobs.items():
        try:
            with (root / f"{key}.log").open("x") as log:
                with subprocess.Popen(
                    job["command"], cwd=REPO, stdout=log, stderr=subprocess.STDOUT
                ) as task:
                    job.update(pid=task.pid, start=time.time())
                    print(key, "pid", task.pid, flush=True)
                    write_json(record, manifest)
                    if task.wait():
                        raise RuntimeError(f"{key} failed, see {log.name}")
            ref = None
            if job["method"] in ("three-row", "spatial-only"):
                ref = manifest["completed"][label(Case(**job["case"])) + "-none"]
            data = inspect(root / key, job, ref)
            manifest["completed"][key] = data
            print(key, "n", data.get("n"), "S", data["total_m2"], "RMS", data["rms"], flush=True)
        except Exception:
            manifest["failed"][key] = traceback.format_exc()
            print(key, manifest["failed"][key], flush=True)
        job["end"] = time.time()
        write_json(record, manifest)
    manifest.update(end=time.time(), status="failed" if manifest["failed"] else "complete")
    write_json(record, manifest)
    return int(bool(manifest["failed"]))


if __name__ == "__main__":
    sys.exit(main())
