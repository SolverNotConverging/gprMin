"""Compare the spatial profile and Whitney on identical frozen PEC and empty meshes."""

import argparse
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
from scipy.constants import c

from gprMax.dgtd.matching import SPATIAL, exchange_weight
from . import scattering
from .factorial import make_case
from .finite_report import integrate, verify_mesh
from .scatter_batch import inspect, label
from .spatial_fit import DATA
from .stock_range import GRID
from .sweep import digest

METHODS = ("none", "spatial-only")


def cases(target):
    yield make_case(target, "axial", 90, 2, 8)
    for direction in scattering.VECTORS:
        for psi in (90, 0):
            yield make_case(target, direction, psi, 2, 0)


def verify(folder, case, method, mesh, ref=None):
    job = dict(case=asdict(case), method=method)
    info = inspect(folder, job, ref)
    if info["mesh_file_sha256"] != digest(mesh):
        raise ValueError("Wrong frozen mesh")
    verify_mesh(folder, case, info)
    with h5py.File(folder / "run.h5") as h:
        group = h["dgtd"]
        a = group.attrs
        if a["interface_matching"] != method:
            raise ValueError("Mislabeled spatial profile")
        np.testing.assert_allclose(a["host_dt"] * c * np.sqrt(3) / case.spacing, 1, rtol=1e-10)
        expected = exchange_weight(a["interface_bound_s2_inv"], a["host_dt"])
        np.testing.assert_allclose(a["exchange_filter_s2"], expected, rtol=1e-12, atol=0)
        if method == "spatial-only":
            np.testing.assert_array_equal(group["yee_storage/rows"][:], SPATIAL)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("target", choices=("pec", "ghost"))
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--single", nargs=2, metavar=("INDEX", "METHOD"))
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for i, case in enumerate(cases(args.target)):
        mesh = DATA / "meshes" / f"{case.band}-{case.target}-standard-h{case.half}.npz"
        ref = None
        for method in METHODS:
            folder = root / (label(case) + "-" + method)
            with patch.object(scattering, "FREQ", GRID):
                if args.single:
                    if args.single == [str(i), method]:
                        scattering.measure(case, method, folder, mesh, args.gpu)
                        return
                    continue
                if not folder.exists():
                    cmd = [
                        sys.executable,
                        "-m",
                        "testing.dgtd.interface_matching.spatial_boxes",
                        str(root),
                        args.target,
                        "--single",
                        str(i),
                        method,
                    ]
                    if args.gpu is not None:
                        cmd.extend(["--gpu", str(args.gpu)])
                    print("Running", folder.name, flush=True)
                    with folder.with_suffix(".log").open("w") as log:
                        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
                info = verify(folder, case, method, mesh, ref)
                if method == "none":
                    ref = info
                with np.load(folder / "fields.npz", allow_pickle=False) as z:
                    if case.target == "pec":
                        n = len(case.freq)
                        metric = scattering.rms_error(
                            z["rcs"][:, : 2 * len(scattering.ANGLE)], z["mie"].reshape(n, -1)
                        )
                    else:
                        metric = integrate(z)
                    results.append(
                        pd.DataFrame(
                            dict(
                                method=method,
                                band=case.band,
                                direction=case.direction,
                                psi=case.psi,
                                frequency_hz=case.freq,
                                value=metric,
                                mesh=info["mesh"],
                                backend=info["backend"],
                                n=info["n"],
                                steps=info["steps"],
                                fields_sha256=info["sha256"]["fields.npz"],
                            )
                        )
                    )
    if args.single:
        parser.error("Invalid job")
    pd.concat(results, ignore_index=True).to_csv(root / (args.target + ".csv"), index=False)


if __name__ == "__main__":
    main()
