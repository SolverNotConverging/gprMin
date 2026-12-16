"""Stage C. Lossless dielectrics at the full global 3-D Yee step.

Both grids contain the same medium. In local impedance and wavelength
units the normalized clock, including DG subcycling, scales as 1/sqrt(er).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd

from gprMax.dgtd.matching import SPATIAL, WHITNEY
from . import modal, strip, sweep, transmission
from .spatial_fit import DATA


def plan():
    """Resolve wavelength in the material, with a common geometric incidence angle."""
    for er in (1, 4, 9):
        for cpw in (10, 8, 6):
            for theta in (0, 30, 45, 55, 65, 70, 75):
                for phi in (0, 45) if theta else (0,):
                    yield dict(
                        case_id=f"er{er}-N{cpw}-a{theta}-p{phi}",
                        er=er,
                        host_cpw=cpw,
                        theta_deg=theta,
                        phi_deg=phi,
                        dg_order=3,
                        fine_cubes_per_host=4,
                        global_factor=1.0,
                        local_factor=1 / np.sqrt(er),
                    )


def signature(case):
    return tuple(
        float(case[k]) for k in ("host_cpw", "theta_deg", "phi_deg", "host_courant_factor")
    )


def solve(folder, case, existing):
    # modal.Wave takes the step measured in cell transit times, relative to 1/sqrt(3).
    inputs = dict(case, host_courant_factor=case["local_factor"])
    wave = modal.Wave(inputs)
    n = modal.clock(wave, WHITNEY, 1)[0]
    source = existing.get(signature(inputs))
    if source is None:
        radiation, lift = modal.oblique.admittance(
            wave.p, wave.r, wave.ky, wave.kz, wave.poles(n)[0]
        )
    else:
        with np.load(DATA / "planar_spectra.npz", allow_pickle=False) as z:
            radiation, lift = z[f"{source}/G_{n}"], z[f"{source}/L_{n}"]
    electric, flux, kx = transmission.principal(wave, n)
    scale = np.cos(wave.w * wave.t / (2 * n)) / np.cos(wave.w * wave.t / 2) / wave.target
    arrays = dict(G=radiation, L=lift, electric=electric, flux=flux)
    results = []
    for profile, rows in (("none", WHITNEY), ("spatial-only", SPATIAL)):
        steps, alpha, bound = modal.clock(wave, rows, 1)
        if steps != n:
            raise ValueError("Each substep count needs its own radiation map")
        r, f = modal.response(wave, rows, alpha, radiation, lift)
        p = modal.power(wave, radiation, f)
        principal = np.sum((f[0].conj() * (flux @ f[0])).real, axis=0) * scale
        reflected = np.sum(abs(r) ** 2, axis=0)
        balance = 1 - reflected - p.sum(axis=0)
        if (
            not all(np.isfinite(x).all() for x in (r, f, p, principal, balance))
            or max(abs(balance)) >= 1e-5
            or min(reflected) <= 0
            or p.min() < -2e-7
            or np.min(principal) < -2e-7
            or np.max(principal - p[0]) > 1e-5
        ):
            raise ArithmeticError("Unresolved power")
        port, samples = strip.fine_period(wave, rows, alpha, radiation, lift)
        sr, sf, diagnostics, _ = strip.measure(wave, rows, port, samples)
        np.testing.assert_allclose(sr, r, atol=1e-8, rtol=0)
        np.testing.assert_allclose(sf, f, atol=1e-8, rtol=0)
        if not diagnostics["fit_condition"] < 1e6:
            raise ArithmeticError("Ill-conditioned strip")
        arrays[f"{profile}_R"] = r
        arrays[f"{profile}_P"] = p
        arrays[f"{profile}_F"] = f
        if profile == "none":
            base, transmitted = reflected, principal
        for j, pol in enumerate(("TM", "TE")):
            results.append(
                dict(
                    **case,
                    profile=profile,
                    pol=pol,
                    n=n,
                    T=wave.t,
                    alpha=alpha,
                    bound=bound,
                    propagates=kx is not None,
                    reflection_dB=10 * np.log10(reflected[j]),
                    gain_dB=10 * np.log10(base[j] / reflected[j]),
                    P_main=principal[j],
                    gain_pp=100 * (principal[j] - transmitted[j]),
                    P_other=p[1:, j].sum(),
                    balance=balance[j],
                    strip_error=float(np.abs(sr - r).max()),
                    pooled=bool(case["theta_deg"]) or pol == "TE",
                    source_case=source or "new",
                )
            )
    path = folder / (case["case_id"] + ".npz")
    np.savez_compressed(path, **arrays)
    return results, sweep.digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    dest = args.dest
    inputs = json.loads((DATA / "checksums.json").read_text())["artifacts"]
    if sweep.digest(DATA / "planar_spectra.npz") != inputs["planar_spectra.npz"]:
        raise ValueError("Archived radiation maps changed")
    existing = {
        signature(c): c["case_id"]
        for c in sweep.cases()
        if int(c["dg_order"]) == 3 and int(c["fine_cubes_per_host"]) == 4
    }
    jobs = {c["case_id"]: c for c in plan()}
    files = [
        Path(__file__),
        sweep.PLAN,
        sweep.REPO / "gprMax/dgtd/matching.py",
        *(Path(m.__file__) for m in (modal, transmission, strip, sweep, modal.oblique)),
    ]
    dest.mkdir(parents=True, exist_ok=False)
    path = dest / "manifest.json"
    manifest = dict(
        status="running",
        jobs=jobs,
        completed={},
        failed={},
        start=time.time(),
        pid=os.getpid(),
        argv=sys.argv,
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sources={p.relative_to(sweep.REPO).as_posix(): sweep.digest(p) for p in files},
        archive=inputs["planar_spectra.npz"],
        rows=SPATIAL.tolist(),
    )
    sweep.write_json(path, manifest)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(solve, dest, v, existing): k for k, v in jobs.items()}
        for future in as_completed(futures):
            key = futures[future]
            try:
                result, sha = future.result()
                rows.extend(result)
                manifest["completed"][key] = sha
                print(key, len(manifest["completed"]), "/", len(jobs), flush=True)
            except Exception:
                manifest["failed"][key] = traceback.format_exc()
                print(key, manifest["failed"][key], flush=True)
            sweep.write_json(path, manifest)
    if rows:
        pd.DataFrame(rows).sort_values(["case_id", "profile", "pol"]).to_csv(
            dest / "materials.csv", index=False
        )
        manifest["csv_sha256"] = sweep.digest(dest / "materials.csv")
    manifest.update(end=time.time(), status="failed" if manifest["failed"] else "complete")
    sweep.write_json(path, manifest)
    return int(bool(manifest["failed"]))


if __name__ == "__main__":
    sys.exit(main())
