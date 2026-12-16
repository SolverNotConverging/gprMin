"""Stage D predeclared sampling and clock-specific modal maps."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from gprMax.dgtd.matching import WHITNEY

from . import modal, spatial_fit, sweep, transmission


def plan():
    for er in (4, 9):
        for c in spatial_fit.production_cases():
            if c["series"] not in ("angle", "pilot", "grazing"):
                continue
            yield case(
                er,
                c["case_id"],
                float(c["host_cpw"]),
                float(c["theta_deg"]),
                float(c["phi_deg"]),
                "train"
                if spatial_fit.training(c)
                else ("grazing" if c["series"] == "grazing" else "validation"),
            )
        for i, (a, p) in enumerate([(14, -31), (33, 12), (47, -38), (56, 41), (63, -16), (72, 29)]):
            for j, n in enumerate((6.3, 8.6, 9.8)):
                yield case(er, f"F{i}{j}", n, a, p, "fresh")


def case(er, key, n, a, p, group):
    return dict(
        case_id=f"e{er}-{key}",
        er=er,
        host_cpw=n,
        theta_deg=a,
        phi_deg=p,
        dg_order=3,
        fine_cubes_per_host=4,
        global_factor=1,
        host_courant_factor=1 / np.sqrt(er),
        group=group,
    )


def generate(root, c, n=None):
    w = modal.Wave(c)
    if n is None:
        n = modal.clock(w, WHITNEY, 1)[0]
    path = root / f"{c['case_id']}-{n}.npz"
    signature = json.dumps([c, n, w.wc.imag], sort_keys=True)
    if path.exists():
        with np.load(path) as z:
            if str(z["signature"]) != signature:
                raise ValueError(path)
    else:
        g, lift = modal.oblique.admittance(w.p, w.r, w.ky, w.kz, w.poles(n)[0])
        e, f, k = transmission.principal(w, n)
        if not all(np.isfinite(x).all() for x in (g, lift, e, f)):
            raise ArithmeticError(c)
        # Independent seeds can visit the same new clock concurrently.
        with NamedTemporaryFile(dir=root, suffix=".part.npz", delete=False) as temp_file:
            temp = Path(temp_file.name)
        np.savez_compressed(
            temp, signature=signature, G=g, L=lift, electric=e, flux=f, propagates=k is not None
        )
        temp.replace(path)
    return path, sweep.digest(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True)
    dest = args.root / "plan.json"
    jobs = list(plan())
    if dest.exists():
        if jobs != json.loads(dest.read_text()):
            raise ValueError("Changed plan")
    else:
        sweep.write_json(dest, jobs)
    jobs.sort(
        key=lambda c: (
            ["train", "validation", "grazing", "fresh"].index(c["group"]),
            c["case_id"].split("-")[1],
        )
    )
    ledger = dict(plan=sweep.digest(dest), completed={}, failed={})
    with ProcessPoolExecutor(args.workers) as pool:
        todo = {pool.submit(generate, args.root, c): c["case_id"] for c in jobs}
        for future in as_completed(todo):
            key = todo[future]
            try:
                path, sha = future.result()
                ledger["completed"][key] = sha
            except Exception as exc:
                ledger["failed"][key] = repr(exc)
            print(key, len(ledger["completed"]), len(ledger["failed"]), flush=True)
            sweep.write_json(args.root / "manifest.json", ledger)
    if ledger["failed"]:
        raise RuntimeError(ledger["failed"])
