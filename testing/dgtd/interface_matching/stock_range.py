"""Retain P2 and P3 stock controls on the same 2–5 GHz frequency grid."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import factorial, scattering
from .scatter_batch import run

GRID = np.arange(2000, 5001, 25) * 1e6
NAMES = {2: ("none", "three-row", "spatial", "temporal", "combined"), 3: ("none", "three-row")}


def selected(folder, meshes, order, target):
    cases = factorial.jobs_for(folder, meshes, None, order, ["axial"], NAMES[order][2:], 8)
    jobs = {}
    for k, job in cases.items():
        if job["case"]["target"] != target:
            continue
        job["command"][2] = "testing.dgtd.interface_matching.stock_range"
        job.update(group="stock-range", frequencies_hz=GRID.tolist())
        jobs[k] = job
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("meshes", type=Path)
    parser.add_argument("--order", type=int, choices=NAMES, required=True)
    parser.add_argument("--target", choices=("pec", "ghost"))
    parser.add_argument("--stock-record", type=int, choices=[8], default=8)
    parser.add_argument("--single", nargs=4, metavar=("CONTROL", "TARGET", "DIRECTION", "PSI"))
    args = parser.parse_args()
    folder, meshes = args.output.resolve(), args.meshes.resolve()
    with patch.object(scattering, "FREQ", GRID):
        if args.single:
            from gprMax.updates.cpu_updates import CPUUpdates

            observe = CPUUpdates.observe_ntff_magnetic

            def tick(obj, iteration):
                observe(obj, iteration)
                if (iteration + 1) % 500 == 0:
                    print(iteration + 1, "host samples of", obj.grid.iterations, flush=True)

            name, target, direction, psi = args.single
            if (
                name not in NAMES[args.order]
                or target not in ("pec", "ghost")
                or not meshes.is_file()
            ):
                raise ValueError("Expected a frozen stock case")
            case = factorial.make_case(target, direction, int(psi), args.order, args.stock_record)
            with (
                patch.object(CPUUpdates, "observe_ntff_magnetic", tick),
                factorial.control(name) as method,
            ):
                scattering.measure(case, method, folder, meshes, None)
            return 0
        if not args.target:
            parser.error("--target is required when planning the run")
        return run(
            folder,
            selected(folder, meshes, args.order, args.target),
            [Path(__file__), Path(factorial.__file__)],
        )


if __name__ == "__main__":
    sys.exit(main())
