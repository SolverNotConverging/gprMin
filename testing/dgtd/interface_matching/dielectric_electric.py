"""Exploratory fit after the first flux check. Keep the original blind data sealed."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from . import sweep
from .dielectric_fit import SPATIAL, WHITNEY, trial, winner
from .dielectric_maps import case, plan
from .dielectric_score import score


def independent():
    for er in (4, 9):
        for j, n in enumerate((6.7, 7.4, 9.1)):
            for i, (theta, phi) in enumerate(
                [(11, 23), (28, -7), (41, 36), (53, -43), (59, 42), (67, 9), (73, -21)]
            ):
                yield case(er, f"E{j}{i}", n, theta, phi, "electric_holdout")


if __name__ == "__main__":
    root, out, archive = map(Path, sys.argv[1:4])
    out.mkdir()
    jobs = [c for c in plan() if c["group"] in ("train", "validation")] + list(independent())
    sweep.write_json(out / "plan.json", jobs)
    with ProcessPoolExecutor(4) as pool:
        if "--frozen" in sys.argv:
            results = json.loads((sweep.REPO / "runs/dgtd_stage_d/electric.json").read_text())[
                "trials"
            ]
        else:
            results = dict(
                pool.map(
                    trial,
                    [
                        (root, e, "electric", label, seed)
                        for e in (4, 9)
                        for label, seed in [("none", WHITNEY), ("vacuum", SPATIAL)]
                    ],
                )
            )
            results.update(
                pool.map(
                    trial,
                    [
                        (root, e, "electric", "adjacent", winner(results, 13 - e, "electric"))
                        for e in (4, 9)
                    ],
                )
            )
        table = json.loads((archive / "fits.json").read_text())["rows"]
        extra = {f"{e}-electric": winner(results, e, "electric") for e in (4, 9)}
        table.update(extra)
        sweep.write_json(archive / "electric.json", dict(trials=results, rows=extra))
        records = []
        ledger = dict(completed={}, failed={})
        tasks = [pool.submit(score, root, out, c, table) for c in jobs]
        for c, t in zip(jobs, tasks):
            key = c["case_id"]
            try:
                data, sha = t.result()
                records.extend(data)
                ledger["completed"][key] = sha
            except Exception as exc:
                ledger["failed"][key] = repr(exc)
            sweep.write_json(out / "manifest.json", ledger)
    if ledger["failed"]:
        raise ArithmeticError(ledger["failed"])
    pd.DataFrame(records).to_csv(out / "electric.csv.gz", index=False)
