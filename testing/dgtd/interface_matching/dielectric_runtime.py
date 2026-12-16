"""Isolated process-local calibration for homogeneous research cases only."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from gprMax.dgtd import coupling, matching, runtime, yee_storage

from . import flux_closure, sweep

FITS = sweep.REPO / "runs/dgtd_stage_d/fits.json"


def select(er, integrator, cubic, factor, medium):
    profile, reason = matching.automatic_profile(integrator, cubic, factor, medium)
    if (
        er in (4, 9)
        and medium.er == er
        and medium.mr == 1
        and integrator == "verlet"
        and cubic
        and np.isclose(factor, 1, rtol=1e-12, atol=0)
    ):
        return "spatial-only", f"Stage D homogeneous er={er}"
    return profile, reason


@contextmanager
def experiment(er, arm):
    if er not in (4, 9) or arm not in ("none", "free", "fixed", "electric"):
        raise ValueError((er, arm))
    key = f"{er}-{arm}"
    source = FITS.with_name("electric.json") if arm == "electric" else FITS
    rows = None if arm == "none" else np.array(json.loads(source.read_text())["rows"][key])
    original = runtime.DGGeometry.write_hdf5

    def record(self, group, backend):
        original(self, group, backend)
        group.attrs.update(calibration_id=key, local_T=1 / np.sqrt(3 * er))

    def resolve(*args):
        if args[-1].er != er or rows is None:
            raise ValueError("Unexpected experimental medium")
        return select(er, *args)

    with (
        patch.object(coupling, "automatic_profile", resolve),
        patch.object(yee_storage, "SPATIAL", rows),
        patch.object(runtime.DGGeometry, "write_hdf5", record),
    ):
        yield rows


def verify(path, er, arm, rows):
    with h5py.File(path) as h:
        a = h["dgtd"].attrs
        assert a["interface_matching_requested"] == ("none" if rows is None else "auto")
        assert a["interface_matching"] == ("none" if rows is None else "spatial-only")
        assert a["interface_matching_reason"] == (
            "explicit selection" if rows is None else f"Stage D homogeneous er={er}"
        )
        assert a["calibration_id"] == f"{er}-{arm}"
        if rows is not None:
            np.testing.assert_array_equal(h["dgtd/yee_storage/rows"][:], rows)
            np.testing.assert_allclose(a["interface_host_step"], a["local_T"], rtol=1e-10)


def cavity(root, er, arm, name, steps, gpu=0):
    folder = root / f"{steps}-{er}-{arm}-{name}"
    folder.mkdir(parents=True)
    method = "none" if arm == "none" else "spatial-only"
    original = runtime.read_mesh

    def uniform(*args, **kw):
        data = original(*args, **kw)
        assert len(data["tet_names"]) == 1
        data["tet_names"] = np.array(["exterior"])
        return data

    with experiment(er, arm) as rows, patch.object(runtime, "read_mesh", uniform):
        result = flux_closure.run(
            folder, name, method, steps, 100 if steps < 500000 else 250, gpu, er=er
        )
        verify(folder / f"{name}-{method}/dgtd_subgrid_p2.h5", er, arm, rows)
    sweep.write_json(folder / "result.json", result)
    print(folder, result["max_drift"], result["loop_s"], flush=True)


if __name__ == "__main__":
    root, er, arm, name, steps = sys.argv[1:6]
    cavity(Path(root), int(er), arm, name, int(steps), None if "--cpu" in sys.argv else 0)
