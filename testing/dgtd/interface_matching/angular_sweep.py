"""Repeat the frozen PEC illuminations with denser angular integration grids."""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

from .scatter_batch import label, run
from .scattering import Case, VECTORS


def plan(order, size):
    # Keep both polarizations and both methods even where the first
    # quadrature was far from a sign change.
    for direction in VECTORS:
        for psi in (90, 0):
            yield Case(target="pec", direction=direction, psi=psi, order=order, quadrature=size)
    if order == 2:
        yield Case(target="pec", band="stock", half=8, pml=6, order=order, quadrature=size)


def jobs_for(root, meshes, gpu, order, sizes):
    jobs = {}
    for size in sizes:
        for case in plan(order, size):
            case.validate()
            path = meshes / f"{case.band}-pec-standard-h{case.half}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
            for method in ("none", "three-row"):
                key = f"{label(case)}-{method}"
                if key in jobs:
                    raise ValueError(f"Duplicate case {key}")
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
                for k, v in asdict(case).items():
                    cmd.extend(["--" + k, str(v)])
                if gpu is not None:
                    cmd.extend(["--gpu", str(gpu)])
                jobs[key] = dict(group="angular", case=asdict(case), method=method, command=cmd)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("meshes", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--order", type=int, choices=(2, 3), required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[24, 36])
    args = parser.parse_args()
    jobs = jobs_for(args.output.resolve(), args.meshes.resolve(), args.gpu, args.order, args.sizes)
    return run(args.output.resolve(), jobs, extra_sources=(Path(__file__),))


if __name__ == "__main__":
    sys.exit(main())
