"""Compare the fixed rows and exchange factorial on long stock PEC records."""

import argparse
from pathlib import Path
import sys

from . import factorial, window_sweep
from .scatter_batch import run


NAMES = ("none", "spatial", "temporal", "combined")


def jobs_for(folder, meshes, gpu, factor):
    cases = factorial.jobs_for(folder, meshes, gpu, 2, ["axial"], list(NAMES[1:]), factor)
    jobs = {}
    for key, job in cases.items():
        if job["case"]["target"] != "pec" or job["control"] not in NAMES:
            continue
        command = [
            sys.executable,
            "-m",
            "testing.dgtd.interface_matching.stock_factor_windows",
            str(folder / key),
            str(meshes),
            "--factor",
            str(factor),
            "--single",
            job["control"],
        ]
        if gpu is not None:
            command.extend(["--gpu", str(gpu)])
        job.update(group="factor-windows", command=command)
        jobs[key] = job
    if tuple(job["control"] for job in jobs.values()) != NAMES:
        raise ValueError("Incomplete factorial")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("meshes", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--factor", type=int, choices=(2, 8, 64, 128), default=128)
    parser.add_argument("--single", choices=NAMES)
    args = parser.parse_args()
    out, meshes = args.output.resolve(), args.meshes.resolve()
    if args.single:
        case = window_sweep.stock("pec", args.factor)
        mesh = meshes / "stock-pec-standard-h8.npz"
        if not mesh.is_file():
            raise FileNotFoundError(mesh)
        with factorial.control(args.single) as method:
            window_sweep.observe(out, mesh, case, method, args.gpu)
        return 0
    return run(
        out,
        jobs_for(out, meshes, args.gpu, args.factor),
        [Path(__file__), Path(factorial.__file__), Path(window_sweep.__file__)],
    )


if __name__ == "__main__":
    sys.exit(main())
