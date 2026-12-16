"""Check magnetic flux in every exterior cell at both common Yee times."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd

from gprMax import config
from gprMax.dgtd import MATCHING_PROFILES
from testing.dgtd.subgrid_stability import run_dgtd

from . import yee_flux
from .cavities import CONFIG, inspect
from .sweep import REPO, digest, write_json


def geometry(link, slow_mass):
    """Recover full-face induction factors and partition the exterior by face ownership."""
    factor = np.ones_like(slow_mass)
    if link.storage is not None:
        h = link.storage.h
        # The curl coefficient is f_H / M_H. In particular f_H is one half
        # on the faces separating the DG volume from a whole exterior cell.
        factor.ravel()[h.ids] = h.mass / h.fraction
    fast = np.zeros_like(factor, bool)
    fast.ravel()[link.h_ids] = True
    near = np.logical_or.reduce([lo | hi for lo, hi in yee_flux.faces(fast)])
    ijk = np.indices(near.shape)
    distances = np.maximum(
        link.lo[:, None, None, None] - ijk, ijk + 1 - link.hi[:, None, None, None]
    )
    outside = (distances > 0).sum(axis=0)
    ring = distances.max(axis=0) == 1
    groups = dict(face=ring & (outside == 1), edge=ring & (outside == 2))
    np.testing.assert_array_equal(near & (outside > 0), groups["face"] | groups["edge"])
    groups.update(yee_flux.flux_cells(link, slow_mass))
    np.testing.assert_array_equal(sum(groups.values()), (outside > 0).astype(int))
    np.testing.assert_allclose(slow_mass[slow_mass > 0], factor[slow_mass > 0], rtol=0, atol=0)
    return factor, groups


def center(fields, factor, half_step, ids, synchronized):
    """H at the integer step, using a half Faraday difference for the slow faces."""
    e = fields[:3]
    h = np.array(fields[3:], copy=True)
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        curl = np.roll(e[b], -1, axis=a) - e[b] - np.roll(e[a], -1, axis=b) + e[a]
        h[c] -= half_step * curl / factor[c]
    # Do not extrapolate the fast faces. Their actual time-n state is available.
    h.ravel()[ids] = synchronized
    return h


def run(folder, name, method, steps, interval, gpu, *, er=1):
    times = iter(np.unique(np.r_[1, np.arange(interval, steps + 1, interval), steps]))
    frames = []

    class FullFlux(run_dgtd.SubgridEnergy):
        def __init__(self, grid, dx):
            super().__init__(grid, dx)
            self.factor, self.groups = geometry(self.link, self.fractions[1])
            self.first = {phase: {} if name == "random" else None for phase in ("half", "full")}
            self.half = self.host_dt / (2 * self.dx * config.m0)

        def measure(self, fields, state, boundary_h):
            energy = super().measure(fields, state, boundary_h)
            step = int(next(times))
            if (step == 1 and name == "random") or step * self.host_dt >= 2e-9:
                full = center(fields, self.factor, self.half, self.link.h_ids, boundary_h)
                published = np.array(fields[3:])
                delta = yee_flux.difference(self.factor * (full - published))
                for phase, h in (("half", published), ("full", full)):
                    for row in yee_flux.sample(h, self.factor, self.groups, self.first[phase]):
                        if step == 1:
                            continue
                        error = np.linalg.norm(delta[self.groups[row["region"]]]) / row["norm"]
                        frames.append(
                            dict(
                                case=name,
                                method=method,
                                phase=phase,
                                step=step,
                                phase_difference=error,
                                **row,
                            )
                        )
            return energy

    # Keep the earlier six-slow-face diagnostic for an independent check in the same run.
    with patch.object(run_dgtd, "SubgridEnergy", FullFlux):
        info = yee_flux.run(folder, name, method, steps, interval, gpu, er=er)
    if next(times, None) is not None or not frames:
        raise ValueError("Incomplete data")
    target = folder / f"{name}-{method}" / "mixed_flux.csv"
    pd.DataFrame(frames).to_csv(target, index=False)
    info["mixed_sha256"] = digest(target)
    return info


def launch(args):
    folder = args.folder
    folder.mkdir(exist_ok=False)
    path = folder / "manifest.json"
    jobs = {
        f"{name}-{mode}": dict(case=name, method=mode)
        for name in args.cases
        for mode in args.profiles
    }
    sources = [
        Path(__file__),
        Path(yee_flux.__file__),
        Path(run_dgtd.__file__),
        REPO / "gprMax/dgtd/yee_storage.py",
        REPO / "gprMax/dgtd/matching.py",
        REPO / "gprMax/dgtd/coupling.py",
        REPO / "gprMax/dgtd/runtime.py",
    ]
    table = dict(
        argv=sys.argv,
        pid=os.getpid(),
        start=time.time(),
        status="running",
        device=os.getenv("CUDA_VISIBLE_DEVICES"),
        sources={str(f.relative_to(REPO)): digest(f) for f in sources},
        jobs=jobs,
        completed={},
        failed={},
        steps=args.steps,
        interval=args.interval,
    )
    write_json(path, table)
    for key, job in jobs.items():
        print(key, flush=True)
        job.update(pid=os.getpid(), start=time.time())
        write_json(path, table)
        try:
            table["completed"][key] = run(
                folder, job["case"], job["method"], args.steps, args.interval, args.gpu
            )
        except Exception:
            table["failed"][key] = traceback.format_exc()
            print(table["failed"][key], flush=True)
        job["end"] = time.time()
        write_json(path, table)
    table.update(status="failed" if table["failed"] else "complete", end=time.time())
    write_json(path, table)
    if table["failed"]:
        raise ArithmeticError("Incomplete flux study")


def read(folder, reference, key, meta):
    path = folder / key
    job = meta["jobs"][key]
    info = inspect(path, meta["steps"], meta["interval"], job["method"])
    info.update(
        flux_sha256=digest(path / "yee_flux.csv"), mixed_sha256=digest(path / "mixed_flux.csv")
    )
    if info != meta["completed"][key]:
        raise ValueError(f"Changed data for {key}")
    table = pd.read_csv(path / "mixed_flux.csv")
    base = pd.read_csv(path / "yee_flux.csv")
    half = table[(table.phase == "half") & table.region.isin(["rows", "outside"])]
    pd.testing.assert_frame_equal(base, half[base.columns].reset_index(drop=True), check_exact=True)
    if (
        not np.isfinite(table.select_dtypes("number")).all().all()
        or not (table.case == job["case"]).all()
        or not (table.method == job["method"]).all()
    ):
        raise ValueError(f"Invalid data for {key}")
    times = np.unique(
        np.r_[np.arange(meta["interval"], meta["steps"] + 1, meta["interval"]), meta["steps"]]
    )
    times = times[times * info["host_dt"] >= 2e-9]
    expected = pd.MultiIndex.from_product(
        [times, ["half", "full"], ["face", "edge", "rows", "outside"], ["weighted", "physical"]],
        names=["step", "phase", "region", "field"],
    )
    if not table.set_index(expected.names).index.sort_values().equals(expected.sort_values()):
        raise ValueError("Missing steps, phases or cells")
    if (
        table.phase_difference.max() > 1e-10
        or table.loc[table.field == "weighted", "relative_change"].max() > 1e-10
    ):
        raise ArithmeticError("Weighted flux failed to close")
    if reference is not None:
        original = reference / key
        if digest(original / "yee_flux.csv") != info["flux_sha256"]:
            raise ArithmeticError("Slow flux diagnostic changed")
        with (
            h5py.File(original / "dgtd_subgrid_p2.h5") as a,
            h5py.File(path / "dgtd_subgrid_p2.h5") as b,
        ):
            for attr in ("mesh_sha256", "dt", "host_dt", "interface_matching"):
                if a["dgtd"].attrs[attr] != b["dgtd"].attrs[attr]:
                    raise ValueError(f"Changed {attr}")
            for rx in ("rx1", "rx2"):
                for name in ("Ex", "Ey", "Ez"):
                    k = f"rxs/{rx}/{name}"
                    np.testing.assert_array_equal(a[k][:], b[k][:])
    return table


def report(folder, dest, reference):
    meta = json.loads((folder / "manifest.json").read_text())
    if (
        meta["status"] != "complete"
        or meta["failed"]
        or meta["jobs"].keys() != meta["completed"].keys()
    ):
        raise ValueError("Unfinished measurements")
    if any(digest(REPO / k) != v for k, v in meta["sources"].items()):
        raise ValueError("Changed sources")
    if reference is not None:
        ref = json.loads((reference / "manifest.json").read_text())
        if ref["status"] != "complete" or ref["jobs"].keys() != meta["jobs"].keys():
            raise ValueError("Missing reference")
    data = pd.concat(
        [read(folder, reference, key, meta) for key in meta["jobs"]], ignore_index=True
    )
    if data.groupby(["case", "region"]).cells.nunique().max() != 1:
        raise ArithmeticError("Changed regions")
    summary = data.groupby(["case", "method", "phase", "region", "field"], as_index=False).agg(
        cells=("cells", "first"),
        samples=("step", "count"),
        divergence=("relative_divergence", "max"),
        change=("relative_change", "max"),
        between_phases=("phase_difference", "max"),
    )
    print(
        summary.groupby(["method", "phase", "region", "field"])[["change", "between_phases"]].max()
    )
    dest.mkdir(exist_ok=True, parents=True)
    summary.to_csv(dest / "flux_closure.csv", index=False)
    data.to_csv(
        dest / "flux_closure.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--cases", nargs="+", choices=list(CONFIG), default=list(CONFIG))
    parser.add_argument(
        "--profiles", nargs="+", choices=MATCHING_PROFILES, default=["none", "three-row"]
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.report:
        report(args.folder, args.report, args.reference)
    else:
        launch(args)
