"""Magnetic flux closure on slow Yee cells in the lossless cavity experiment.

Every face in a cell must be on the same half-step. Exclude the mixed-clock
cells at the DG surface. Compare the physical field with the storage-weighted
field and keep the raw differences for a separate analysis of random starts.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

from gprMax.dgtd.yee_storage import Storage
from testing.dgtd.subgrid_stability import run_dgtd
from .cavities import CONFIG, inspect
from .sweep import digest, write_json


def faces(array):
    """Return the minus and plus samples of each normal component."""
    for axis, field in enumerate(array):
        left, right = [slice(None, -1)] * 3, [slice(None, -1)] * 3
        right[axis] = slice(1, None)
        yield field[tuple(left)], field[tuple(right)]


def difference(array):
    return sum(plus - minus for minus, plus in faces(array))


def flux_cells(link, mass):
    """Keep two disjoint regions common to Whitney and the matched calculation."""
    # The monitor sets fast and interior weights to zero. Use the same band
    # of incident cells even for Whitney, whose exterior weights are one.
    sites = Storage(link.lo, link.hi, mass.shape[1:], True)
    active = np.zeros_like(mass, dtype=bool)
    active.ravel()[sites.ids] = True
    slow = np.logical_and.reduce([(lo > 0) & (hi > 0) for lo, hi in faces(mass)])
    band = np.logical_or.reduce([lo | hi for lo, hi in faces(active)])
    return {"rows": slow & band, "outside": slow & ~band}


def sample(fields, mass, masks, initial):
    """Normalize each flux residual by the field norm on the same cells."""
    h = np.asarray(fields)
    amplitude2 = sum((left**2 + right**2) / 2 for left, right in faces(h))
    for name, values in (("physical", h), ("weighted", mass * h)):
        div = difference(values)
        first = initial.setdefault(name, div) if initial is not None else 0.0
        delta = div - first
        for region, mask in masks.items():
            scale = np.sqrt(amplitude2[mask].sum())
            if not np.isfinite(scale) or scale <= 0:
                raise ArithmeticError("Unresolved Yee magnetic field")
            yield dict(
                field=name,
                region=region,
                cells=int(mask.sum()),
                norm=scale,
                relative_divergence=np.linalg.norm(div[mask]) / scale,
                relative_change=np.linalg.norm(delta[mask]) / scale,
                peak_change=np.max(abs(delta[mask])),
            )


def run(folder, name, method, steps, interval, gpu, *, er=1):
    output = folder / f"{name}-{method}"
    params = dict(
        graded=name == "graded",
        loaded=name == "loaded",
        pec=name == "pec",
        match_yee=name == "aligned",
        box_cells=4 if name in ("aligned", "large") else 2,
        seed=20261215 if name == "random" else None,
    )
    samples = []
    indices = iter(np.unique(np.r_[1, np.arange(interval, steps + 1, interval), steps]))

    class Observer(run_dgtd.SubgridEnergy):
        def __init__(self, grid, dx):
            super().__init__(grid, dx)
            self.masks = flux_cells(self.link, self.fractions[1])
            self.start = {} if name == "random" else None

        def measure(self, fields, state, boundary_h):
            energy = super().measure(fields, state, boundary_h)
            n = int(next(indices))
            if (n == 1 and self.start is not None) or n * self.host_dt >= 2e-9:
                # The driven experiment starts at zero magnetic field. A
                # randomized state has nonzero divergence already at step 1.
                for item in sample(fields[3:], self.fractions[1], self.masks, self.start):
                    if n == 1:
                        continue
                    samples.append(dict(case=name, method=method, step=n, **item))
            return energy

    with patch.object(run_dgtd, "SubgridEnergy", Observer):
        run_dgtd.run(
            output,
            2,
            steps,
            interval,
            gpu,
            host_courant=1.0,
            probes=True,
            interface_matching="auto" if er != 1 and method == "spatial-only" else method,
            exterior_er=er,
            **params,
        )
    result = inspect(output, steps, interval, method)
    if next(indices, None) is not None or not samples:
        raise ArithmeticError("Incomplete sample set")
    path = output / "yee_flux.csv"
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=samples[0].keys())
        writer.writeheader()
        writer.writerows(samples)
    result["flux_sha256"] = digest(path)
    return result


def report(folder, destination):
    """Compare actual receiver arrays to the original CUDA screen without this observer."""
    import h5py
    import pandas as pd

    m = json.loads((folder / "manifest.json").read_text())
    if (
        m["status"] != "complete"
        or m["failed"]
        or m["completed"].keys() != m["jobs"].keys()
        or m["source"] != digest(Path(__file__))
    ):
        raise ValueError("Missing or changed flux checks")
    frames = []
    for key, job in m["jobs"].items():
        info = inspect(folder / key, m["steps"], m["interval"], job["method"])
        path = folder / key / "yee_flux.csv"
        info["flux_sha256"] = digest(path)
        if info != m["completed"][key]:
            raise ValueError("Changed flux run")
        df = pd.read_csv(path)
        if not np.isfinite(df.select_dtypes("number")).all().all():
            raise ArithmeticError("Nonfinite divergence")
        if not ((df.case == job["case"]) & (df.method == job["method"])).all():
            raise ValueError("Wrong flux control")
        times = np.unique(
            np.r_[np.arange(m["interval"], info["steps"] + 1, m["interval"]), info["steps"]]
        )
        times = times[times * info["host_dt"] >= 2e-9]
        if len(df) != 4 * len(times) or df.duplicated(["step", "region", "field"]).any():
            raise ValueError("Incomplete diagnostic grid")
        for region in ("rows", "outside"):
            for field in ("physical", "weighted"):
                np.testing.assert_array_equal(
                    df[(df.region == region) & (df.field == field)].step, times
                )
        reference = (
            "screen-a" if job["case"] in ("vacuum", "loaded", "pec", "random") else "screen-b"
        )
        original = folder.parent / reference / key / "dgtd_subgrid_p2.h5"
        with h5py.File(original) as a, h5py.File(folder / key / original.name) as b:
            if a["dgtd"].attrs["mesh_sha256"] != info["mesh"]:
                raise ValueError("Different mesh in divergence check")
            for name in ("rx1", "rx2"):
                for component in ("Ex", "Ey", "Ez"):
                    k = f"rxs/{name}/{component}"
                    np.testing.assert_allclose(
                        a[k][: info["steps"]], b[k][:], atol=1e-12, rtol=1e-11
                    )
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    if combined.groupby(["case", "region"]).cells.nunique().max() != 1:
        raise ArithmeticError("Unexpected variation in monitored cell count")
    destination.mkdir(exist_ok=True, parents=True)
    combined.to_csv(
        destination / "yee_flux.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    summary = combined.groupby(["case", "method", "region", "field"], as_index=False).agg(
        cells=("cells", "first"),
        samples=("step", "count"),
        divergence=("relative_divergence", "max"),
        max_change=("relative_change", "max"),
        peak_change=("peak_change", "max"),
    )
    summary.to_csv(destination / "yee_flux.csv", index=False)
    print(summary.groupby(["method", "region", "field"]).max_change.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--cases", nargs="+", choices=list(CONFIG), default=list(CONFIG))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    folder = args.folder
    if args.report:
        return report(folder, args.report)
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "manifest.json"
    jobs = {
        name + "-" + mode: dict(case=name, method=mode)
        for name in args.cases
        for mode in ("none", "three-row")
    }
    record = dict(
        argv=sys.argv,
        pid=os.getpid(),
        start=time.time(),
        status="running",
        device=os.getenv("CUDA_VISIBLE_DEVICES"),
        source=digest(Path(__file__)),
        jobs=jobs,
        completed={},
        failed={},
        steps=args.steps,
        interval=args.interval,
    )
    write_json(path, record)
    for key, job in jobs.items():
        try:
            print(key, flush=True)
            job.update(start=time.time(), pid=os.getpid())
            write_json(path, record)
            record["completed"][key] = run(
                folder, job["case"], job["method"], args.steps, args.interval, args.gpu
            )
        except Exception:
            record["failed"][key] = traceback.format_exc()
            print(record["failed"][key], flush=True)
        job.update(end=time.time())
        write_json(path, record)
    record.update(status="failed" if record["failed"] else "complete", end=time.time())
    write_json(path, record)
    if record["failed"]:
        raise ArithmeticError("Incomplete flux tests")


if __name__ == "__main__":
    main()
