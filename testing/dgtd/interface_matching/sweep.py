"""Recompute the planned scattering cases, with atomic per-case records.

Run with OPENBLAS_NUM_THREADS=1 python -m testing.dgtd.interface_matching.sweep OUT.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy

from . import modal, strip
from .modal import FROZEN, REPO, WHITNEY

PLAN = FROZEN / "planned_planar_cases.csv"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def cases():
    with PLAN.open() as file:
        rows = list(csv.DictReader(file))
    if [row["case_id"] for row in rows] != [f"Y{i:03}" for i in range(1, 249)]:
        raise ValueError("Expected the original 248-case plan")
    return rows


def solve(folder, case, eta=1e-8):
    started = time.monotonic()
    key = case["case_id"]
    wave = modal.Wave(case, eta)
    maps = {}
    results, arrays = [], {}
    floor, fit = strip.measure(wave, WHITNEY)
    arrays["uniform"] = floor
    if np.max(abs(floor)) > 1e-10 or fit["fit_residual"] > 1e-10:
        raise ValueError("Uniform Yee continuation failed")
    baseline = {}
    for model, rows, scale, (n, a, bound) in modal.variants(
        wave, float(case["theta_deg"]) in (0, 45)
    ):
        # Each job fixes the geometry, direction, frequency, host clock and eta.
        # All controls with the same realized n reuse this exact radiation map.
        if n not in maps:
            mu, _, _ = wave.poles(n)
            g, l = modal.oblique.admittance(wave.p, wave.r, wave.ky, wave.kz, mu)
            cutoff, overlap, propagates = modal.bulk_cutoff(wave, n)
            if not np.isfinite(g).all() or overlap < 0.95:
                raise ArithmeticError("Invalid DG radiation map or ambiguous principal mode")
            maps[n] = g, l, cutoff, overlap, propagates
            arrays[f"G_{n}"] = g
            arrays[f"L_{n}"] = l
        g, l, cutoff, overlap, propagates = maps[n]
        mr, mf = modal.response(wave, rows, a, g, l)
        port, samples = strip.fine_period(wave, rows, a, g, l)
        sr, sf, check, trace = strip.measure(wave, rows, port, samples)
        arrays[f"trace_{model}"] = trace
        check.update(
            complex_R_error=float(abs(mr - sr).max()),
            drive_error=float(abs(mf - sf).max()),
            yee_floor=float(abs(floor).max()),
        )
        if (
            max(v for k, v in check.items() if k != "fit_condition") > 1e-8
            or check["fit_condition"] > 1e6
        ):
            raise ArithmeticError(f"Strip mismatch for {key} {model}: {check}")
        for kind, reflection, spectrum in (("half-space", mr, mf), ("periodic strip", sr, sf)):
            p = modal.power(wave, g, spectrum)
            arrays[f"{kind}_{model}_power"] = p
            arrays[f"{kind}_{model}_spectrum"] = spectrum
            arrays[f"{kind}_{model}_R"] = reflection
            for j, pol in enumerate(("TM", "TE")):
                co, cross = reflection[j, j], reflection[1 - j, j]
                reflected = abs(co) ** 2 + abs(cross) ** 2
                db = 10 * np.log10(reflected)
                p0, other = p[0, j], p[1:, j].sum()
                error = 1 - reflected - p0 - other
                valid = bool(
                    np.isfinite([db, p0, other, error]).all()
                    and p[:, j].min() > -2e-7
                    and p0 <= 1.000001
                    and abs(error) < 1e-5
                    and reflected <= 1.000001
                )
                if model == "Whitney":
                    baseline[kind, pol] = db, p0
                refdb, refp = baseline[kind, pol]
                effective = wave.target[j] * (1 - co) / (1 + co)
                drive = spectrum[0, j, j]
                values = dict(
                    **case,
                    calculation=kind,
                    model=model,
                    pol=pol,
                    eta=eta,
                    n=n,
                    T=wave.t,
                    h=wave.t / n,
                    alpha=a,
                    exchange_scale=scale,
                    bound=bound,
                    weights=json.dumps(rows.tolist()),
                    xi=wave.x,
                    ky=wave.ky,
                    kz=wave.kz,
                    normal_flux=wave.target[j],
                    dg_cutoff=cutoff,
                    bulk_overlap=overlap,
                    fundamental_propagates=propagates,
                    co_re=co.real,
                    co_im=co.imag,
                    cross_re=cross.real,
                    cross_im=cross.imag,
                    phase_deg=np.angle(co, deg=True),
                    power=reflected,
                    total_dB=db,
                    gain_dB=refdb - db,
                    drive_re=drive.real,
                    drive_im=drive.imag,
                    drive_phase=np.angle(drive, deg=True),
                    target=wave.target[j],
                    Y_re=effective.real,
                    Y_im=effective.imag,
                    P0=p0,
                    P_other=other,
                    P0_gain_pp=100 * (p0 - refp),
                    balance_error=error,
                    valid=valid,
                    near_null=bool(np.sqrt(reflected) < 100 * abs(floor).max()),
                    **check,
                )
                results.append(values)
    archive = folder / f"{key}.npz"
    np.savez_compressed(archive, **arrays)
    path = folder / f"{key}.csv"
    with path.with_suffix(".part").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    path.with_suffix(".part").replace(path)
    return dict(
        rows=len(results),
        invalid=sum(not row["valid"] for row in results),
        seconds=time.monotonic() - started,
        csv_sha256=digest(path),
        raw_sha256=digest(archive),
    )


def run(folder, jobs, workers, eta):
    folder.mkdir(exist_ok=False, parents=True)
    files = [
        Path(__file__),
        Path(modal.__file__),
        Path(strip.__file__),
        FROZEN / "oblique.py",
        FROZEN / "joint.json",
        PLAN,
        REPO / "gprMax/dgtd/matching.py",
        REPO / "gprMax/dgtd/reference.py",
        *(REPO / "testing/dgtd/planar_interface" / f for f in ("bloch.py", "planar.py")),
    ]
    manifest = dict(
        argv=sys.argv,
        pid=os.getpid(),
        start=time.time(),
        eta=eta,
        workers=workers,
        sources={str(f.relative_to(REPO)): digest(f) for f in files},
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        jobs={row["case_id"]: row for row in jobs},
        completed={},
        failed={},
        status="running",
    )
    path = folder / "manifest.json"
    write_json(path, manifest)
    print(folder, manifest["pid"], len(jobs), "cases", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        tasks = {pool.submit(solve, folder, row, eta): row["case_id"] for row in jobs}
        for result in as_completed(tasks):
            key = tasks[result]
            try:
                record = result.result()
                manifest["completed"][key] = record
                print(
                    key,
                    record["rows"],
                    "values,",
                    record["invalid"],
                    "invalid,",
                    round(record["seconds"], 2),
                    "s",
                    flush=True,
                )
            except Exception:
                manifest["failed"][key] = traceback.format_exc()
                print(key, manifest["failed"][key], flush=True)
            write_json(path, manifest)
    valid = not manifest["failed"] and not any(r["invalid"] for r in manifest["completed"].values())
    manifest.update(status="complete" if valid else "failed", end=time.time())
    write_json(path, manifest)
    if not valid:
        raise ValueError("Some cases failed validation, see manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--eta", type=float, default=1e-8)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=248)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--fine-cubes", type=int, help="Override r for a resolution control")
    parser.add_argument("--stress", action="store_true", help="Add two archived weak cases")
    args = parser.parse_args()
    jobs = cases()[args.first - 1 : args.last]
    if args.ids:
        jobs = [case for case in jobs if case["case_id"] in args.ids]
    if args.fine_cubes:
        jobs = [dict(row, fine_cubes_per_host=str(args.fine_cubes)) for row in jobs]
    if args.stress:
        for key, cpw, theta, phi in (("S001", 7.5, 57, 42), ("S002", 6.25, 71, 7)):
            jobs.append(
                dict(
                    cases()[0],
                    case_id=key,
                    series="stress",
                    host_cpw=str(cpw),
                    theta_deg=str(theta),
                    phi_deg=str(phi),
                )
            )
    if not jobs or not 0 < args.eta <= 1e-7:
        parser.error("Choose planned cases and a small positive outgoing regularizer")
    jobs.sort(key=lambda row: row["case_id"] != "Y005")
    run(args.folder, jobs, args.workers, args.eta)


if __name__ == "__main__":
    main()
