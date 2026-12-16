"""Resolve the stock sphere's moving late line on a common, denser frequency grid."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import factorial, scattering
from .scatter_batch import run

ORIGINAL = scattering.FREQ.copy()
DENSE = np.arange(3750, 5001, 25) * 1e6
GRID = np.union1d(ORIGINAL, DENSE)
CLOCKS = (0.75, 0.64, 0.54, 0.36)


def plan(root, meshes, dg):
    jobs = factorial.jobs_for(root, meshes, None, 2, ["axial"], [], stock_record=8)
    for job in jobs.values():
        job["group"] = "stock-band"
        job["frequencies_hz"] = GRID.tolist()
        job["dg_courant"] = dg
        job["command"][2] = "testing.dgtd.interface_matching.stock_band"
        job["command"].extend(["--dg-courant", str(dg)])
    return {
        k: job
        for target in ("pec", "ghost")
        for k, job in jobs.items()
        if job["case"]["target"] == target
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("meshes", type=Path)
    parser.add_argument("--dg-courant", required=True, type=float, choices=CLOCKS)
    parser.add_argument("--single", nargs=4, metavar=("PROFILE", "TARGET", "DIRECTION", "PSI"))
    parser.add_argument("--order", type=int, choices=[2], default=2)
    parser.add_argument("--stock-record", type=int, choices=[8], default=8)
    args = parser.parse_args()
    root, meshes = args.output.resolve(), args.meshes.resolve()
    # Only the observation frequencies change. Keep both the public solver
    # and the original 2–5 GHz acquisition available to other experiments.
    with patch.object(scattering, "FREQ", GRID):
        if args.single:
            name, target, direction, psi = args.single
            if target not in ("pec", "ghost") or not meshes.is_file():
                raise ValueError("Expected a stock target and its frozen mesh")
            case = factorial.make_case(target, direction, int(psi), args.order, args.stock_record)
            scattering.measure(case, name, root, meshes, None, dg_courant=args.dg_courant)
            return 0
        jobs = plan(root, meshes, args.dg_courant)
        return run(root, jobs, [Path(__file__), Path(factorial.__file__)])


if __name__ == "__main__":
    sys.exit(main())
