"""Paired field residuals and refinement. One model at a time in each worker."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import material_box as box
from . import mesh_convergence, sweep
from .dielectric_runtime import experiment, verify


def batch(job):
    root, er, direction, size, order, gpu = job[:6]
    cubes = job[6] if len(job) > 6 else 4
    box.ANGLES.update(axis0=((1, 0, 0), 0), face0=((1, 1, 0), 0))
    key = f"e{er}-{direction}-{size}-p{order}"
    ref = uniform = None
    arms = (
        ("electric",)
        if len(job) > 7 and job[7] in ("electric", "electric_boxes")
        else ("yee", "none", "free", "fixed")
    )
    if len(job) > 7 and job[7] == "control":
        arms = (*arms, "electric")
    if arms == ("electric",) and direction != "refine":
        ctrl = root.parent / "boxes"
        uniform = np.load(ctrl / f"{key}-yee/fields.npy")
        ref = json.loads((ctrl / f"{key}-none/info.json").read_text())
    for arm in arms:
        method = arm if arm in ("yee", "none") else "auto"
        folder = root / f"{key}-{arm}"
        if (folder / "info.json").exists():
            info = json.loads((folder / "info.json").read_text())
            if direction != "refine":
                fields = np.load(folder / "fields.npy")
        else:
            with experiment(er, "none" if arm == "yee" else arm) as rows:
                if direction == "refine":
                    info = mesh_convergence.simulate(
                        folder, size, method, round(200 * np.sqrt(er)), er=er
                    )
                else:
                    info, fields = box.run(
                        folder,
                        er,
                        direction,
                        method,
                        size=size,
                        order=order,
                        rows=rows,
                        gpu=gpu,
                        cubes=cubes,
                    )
                    np.save(folder / "fields.npy", fields)
                    residual, power, valid = box.residual(
                        fields, fields if arm == "yee" else uniform
                    )
                    info.update(
                        residual=residual.tolist(), power=power.tolist(), valid=valid.tolist()
                    )
                if arm != "yee":
                    verify(folder / "run.h5", er, arm, rows)
                info.update(
                    arm=arm, er=er, direction=direction, size=size, order=order, cubes=cubes
                )
                sweep.write_json(folder / "info.json", info)
        if arm == "yee":
            if direction != "refine":
                uniform = fields
        else:
            if ref is not None and any(info[k] != ref[k] for k in ("mesh", "n", "dt")):
                raise ValueError("Unpaired comparison")
            ref = info
        print(key, arm, info.get("residual", info.get("difference_to_yee")), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True)
    mode = sys.argv[2]
    if mode == "control":
        jobs = [
            (root / f"p2r{r}", e, d, 2, 2, None, 2 * r, mode)
            for r in (1, 2)
            for d in ("axis90", "axis0", "face90", "face0", "body90", "body0")
            for e in (4, 9)
        ]
        for folder in {job[0] for job in jobs}:
            folder.mkdir(exist_ok=True)
        with ProcessPoolExecutor(int(sys.argv[3])) as pool:
            list(pool.map(batch, jobs))
    elif mode == "electric":
        with ProcessPoolExecutor(2) as pool:
            list(
                pool.map(
                    batch,
                    [
                        (root, e, "refine", s, 2, None, 4, "electric")
                        for s in (1, 2, 3)
                        for e in (4, 9)
                    ],
                )
            )
    elif mode == "matched":
        for er in (4, 9):
            batch((root, er, sys.argv[3], 2, 3, 0, 8))
    elif mode == "gpu":
        for er in (4, 9):
            batch((root, er, "axis90", 2, 3, 0))
    else:
        cases = (
            [("refine", s, 2) for s in (1, 2, 3)]
            if mode == "refine"
            else [
                (d, s, p)
                for d in ("axis90", "axis0", "face90", "face0", "body90", "body0")
                for s, p in ((2, 3), (4, 2))
            ]
        )
        with ProcessPoolExecutor(int(sys.argv[3])) as pool:
            list(
                pool.map(
                    batch, [(root, e, d, s, p, None, 4, mode) for d, s, p in cases for e in (4, 9)]
                )
            )
