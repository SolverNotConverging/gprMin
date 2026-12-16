"""Independent full-step directions after freezing the fit and the earlier Y219 scan."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gprMax.dgtd.matching import SPATIAL, WHITNEY
from . import clock_probe, modal, sweep, transmission
from .spatial_fit import Sample


def fresh():
    for i, (theta, phi) in enumerate(((8, -41), (31, 17), (52, -36), (59, 42), (68, 9), (74, -28))):
        for j, cpw in enumerate((6.15, 8.3, 9.6)):
            yield dict(
                case_id=f"N{3 * i + j:03}",
                series="fresh",
                theta_deg=theta,
                phi_deg=phi,
                host_cpw=cpw,
                host_courant_factor=1.0,
                dg_order=3,
                fine_cubes_per_host=4,
            )


def solve(case):
    wave = modal.Wave(case)
    n = modal.clock(wave, WHITNEY, 1)[0]
    if "stored" in case:
        filename, checksum = case["stored"]
        if sweep.digest(filename) != checksum:
            raise ValueError("Unverified radiation data")
        with np.load(filename, allow_pickle=False) as z:
            g, lift = z[f"G_{n}"], z[f"L_{n}"]
    else:
        g, lift = modal.oblique.admittance(wave.p, wave.r, wave.ky, wave.kz, wave.poles(n)[0])
    e, f, k = transmission.principal(wave, n)
    if k is None:
        raise ValueError("No propagating principal branch")
    key = case["case_id"]
    return {f"{key}/G_{n}": g, f"{key}/L_{n}": lift, key: np.stack([e, f])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--build", action="store_true", help="Regenerate all radiation and principal maps"
    )
    parser.add_argument(
        "--reuse", type=Path, help="Original clock-probe folder for the supplementary angles"
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    path = args.dest / "probe_maps.npz"
    cases = list(fresh()) + [
        c for c in clock_probe.design() if float(c["host_courant_factor"]) == 1
    ]
    if args.build:
        jobs = [dict(c) for c in cases]
        if args.reuse:
            record = json.loads((args.reuse / "manifest.json").read_text())
            for case in jobs:
                key = case["case_id"]
                if case["series"] == "clock probe":
                    if case != record["jobs"][key]:
                        raise ValueError("Changed clock probe")
                    case["stored"] = (
                        args.reuse / (key + ".npz"),
                        record["completed"][key]["raw_sha256"],
                    )
        with ProcessPoolExecutor(args.workers) as pool:
            maps = {}
            for i, values in enumerate(pool.map(solve, jobs)):
                maps.update(values)
                if (i + 1) % 10 == 0:
                    print(i + 1, "maps ready", flush=True)
        np.savez_compressed(path, **maps)
    records = []
    with np.load(path, allow_pickle=False) as maps:
        for case in cases:
            s = Sample(case, maps, maps)
            corrected = s.evaluate(SPATIAL, check=True)
            for j, pol in enumerate(("TM", "TE")):
                base = s.ref[:, j]
                q = corrected[:, j]
                records.append(
                    dict(
                        **case,
                        pol=pol,
                        whitney_dB=10 * np.log10(base[0]),
                        corrected_dB=10 * np.log10(q[0]),
                        gain_dB=10 * np.log10(base[0] / q[0]),
                        gain_pp=100 * (q[1] - base[1]),
                        P_main=q[1],
                        P_other=q[2],
                        phase_deg=np.rad2deg(q[3]),
                    )
                )
    result = pd.DataFrame(records)
    result.to_csv(args.dest / "probe.csv", index=False)
    print(
        result.groupby(["series", "host_courant_factor", "pol"]).gain_dB.agg(
            ["size", "min", "median", lambda x: (x > 0).sum()]
        )
    )


if __name__ == "__main__":
    main()
