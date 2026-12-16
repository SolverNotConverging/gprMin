"""Run, cross-check and checkpoint paired full-Courant closed-box tests."""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import h5py
import numpy as np

from .sweep import REPO, digest, write_json

RUN = "testing/dgtd/subgrid_stability/run_dgtd.py"
CONFIG = {
    "vacuum": [],
    "loaded": ["--loaded"],
    "pec": ["--pec"],
    "random": ["--seed", "20261215"],
    "large": ["--box-cells", "4"],
    "aligned": ["--box-cells", "4", "--match-yee"],
    "graded": ["--graded"],
}


def inspect(folder, steps, interval, profile, order=2):
    stem = folder / f"dgtd_subgrid_p{order}"
    meta = json.loads(stem.with_suffix(".json").read_text())
    x = np.genfromtxt(stem.with_suffix(".csv"), delimiter=",", names=True)
    expected = np.unique(np.r_[1, np.arange(interval, steps + 1, interval), steps])
    if meta["outcome"] != "completed" or not np.array_equal(x["step"], expected):
        raise ValueError(f"Incomplete cavity run {folder}")
    if not all(np.isfinite(x[key]).all() for key in x.dtype.names):
        raise ArithmeticError(f"Nonfinite energy in {folder}")
    times, field, energy = x["time_s"], x["exclusive_leapfrog_energy_J"], x["modified_energy_J"]
    early = (times >= 2e-9) & (times <= 6e-9)
    late = times >= times[-1] - 4e-9
    post = times > meta["source_stop_s"] + 2 * meta["host_dt_s"]
    if not early.any() or not post.any() or np.min(energy[post]) <= 0:
        raise ValueError("Insufficient or nonpositive source-free record")
    ref = np.median(energy[early])
    drift = np.abs(energy[post] / ref - 1)
    with h5py.File(stem.with_suffix(".h5")) as h:
        a = h["dgtd"].attrs
        if (
            a["interface_matching"] != profile
            or h.attrs["Iterations"] != steps
            or a["mesh_sha256"] != meta["mesh_hash"]
            or a["dt"] != meta["dg_dt_s"]
            or 2 * a["substeps_per_half_step"] != meta["dg_steps_per_host"]
        ):
            raise ValueError("Inconsistent profile, mesh or clock metadata")
        if profile != "none":
            for name in ("E", "H"):
                mass = h[f"dgtd/yee_storage/{name}_mass"][:]
                ids = h[f"dgtd/yee_storage/{name}_ids"][:]
                if (
                    mass.min() <= 0
                    or not np.isfinite(mass).all()
                    or np.unique(ids).size != len(mass)
                ):
                    raise ValueError("Nonpositive or duplicate Yee storage")
            np.testing.assert_array_equal(h["dgtd/yee_storage/rows"][:], meta["rows"])
        rx = np.asarray(
            [group[key][:] for group in h["rxs"].values() for key in ("Ex", "Ey", "Ez")]
        )
        if rx.shape != (6, steps) or not np.isfinite(rx).all():
            raise ValueError("Missing or nonfinite receiver traces")
    length = min(16384, steps // 2)
    window = np.hanning(length)
    spectrum = np.linalg.norm(
        np.fft.rfft((rx[:, -length:] - rx[:, -length:].mean(1)[:, None]) * window), axis=0
    )
    freq = np.fft.rfftfreq(length, meta["host_dt_s"])
    summary = dict(
        mesh=meta["mesh_hash"],
        n=meta["dg_steps_per_host"],
        host_dt=meta["host_dt_s"],
        steps=steps,
        post_samples=int(post.sum()),
        max_drift=float(max(drift)),
        field_ratio=float(np.median(field[late]) / np.median(field[early])),
        peak_field_ratio=float(field[post].max() / np.median(field[early])),
        peak_hz=float(freq[np.argmax(spectrum)]),
        peak_step=int(x["step"][post][drift.argmax()]),
        div_b=meta["dg_broken_div_b"],
        jump_b=meta["dg_normal_b_jump"],
        dt=meta["dg_dt_s"],
        tets=meta["tetrahedra"],
        min_edge_m=meta["min_edge_m"],
        corrected_e=meta.get("interface_corrected_e", 0),
        corrected_h=meta.get("interface_corrected_h", 0),
        backend=meta["backend"],
        setup_s=meta["setup_wall_s"],
        loop_s=meta["loop_wall_s"],
        sha256={ext: digest(stem.with_suffix(ext)) for ext in (".csv", ".json", ".h5")},
    )
    if max(drift) > 5e-10 or np.max(spectrum) <= 0:
        raise ArithmeticError(f"Invariant drift or missing signal: {summary}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+", choices=list(CONFIG), default=list(CONFIG))
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--host-courant", type=float, default=1.0)
    parser.add_argument(
        "--profiles", nargs="+", choices=["none", "three-row"], default=["none", "three-row"]
    )
    parser.add_argument("--integrator", choices=["verlet", "lts-verlet"], default="verlet")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    files = [
        RUN,
        "gprMax/dgtd/yee_storage.py",
        "gprMax/dgtd/matching.py",
        "gprMax/dgtd/coupling.py",
        "gprMax/dgtd/runtime.py",
        "gprMax/updates/cpu_updates.py",
        "gprMax/updates/cuda_updates.py",
        "gprMax/updates/updates.py",
        str(Path(__file__).resolve().relative_to(REPO)),
    ]
    jobs = {}
    runner = [RUN]
    if args.integrator == "lts-verlet":
        files.extend(["testing/dgtd/interface_matching/lts_cavity.py", "gprMax/dgtd/lts.py"])
        runner = ["-m", "testing.dgtd.interface_matching.lts_cavity"]
    for name in args.cases:
        for profile in args.profiles:
            key = f"{name}-{profile}"
            cmd = [
                sys.executable,
                *runner,
                "--steps",
                str(args.steps),
                "--order",
                str(args.order),
                "--interval",
                str(args.interval),
                "--host-courant",
                str(args.host_courant),
                "--integrator",
                args.integrator,
                "--probes",
                "--interface-matching",
                profile,
                *CONFIG[name],
                "--output",
                str(root / key),
            ]
            if args.gpu is not None:
                cmd.extend(["--gpu", str(args.gpu)])
            jobs[key] = dict(command=cmd, case=name, profile=profile)
    manifest = dict(
        argv=sys.argv,
        pid=os.getpid(),
        status="running",
        start=time.time(),
        jobs=jobs,
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sources={p: digest(REPO / p) for p in files},
        device=os.environ.get("CUDA_VISIBLE_DEVICES"),
        completed={},
        failed={},
    )
    record = root / "manifest.json"
    write_json(record, manifest)
    refs = {}
    for key, job in jobs.items():
        try:
            with (root / f"{key}.log").open("x") as stream:
                with subprocess.Popen(
                    job["command"], cwd=REPO, stdout=stream, stderr=subprocess.STDOUT
                ) as task:
                    print(key, "pid", task.pid, flush=True)
                    job.update(pid=task.pid, start=time.time())
                    write_json(record, manifest)
                    if task.wait():
                        raise RuntimeError(f"{key} failed, see {stream.name}")
            data = inspect(root / key, args.steps, args.interval, job["profile"], args.order)
            ref = refs.setdefault(job["case"], data)
            for field in ("mesh", "steps", "host_dt", "backend"):
                if ref[field] != data[field]:
                    raise ValueError(f"Unpaired {field} for {key}")
            manifest["completed"][key] = data
            print(
                key,
                data["n"],
                "substeps, drift",
                data["max_drift"],
                "ratio",
                data["field_ratio"],
                flush=True,
            )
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
