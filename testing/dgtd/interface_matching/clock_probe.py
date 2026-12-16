"""Post hoc angle scan around Y219. Leave the planned denominator and weights fixed."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from .charts import BLUE, INK, MUTED, TEAL, heading, plt, save
from .planar_report import KEY, batch
from .sweep import cases, digest, run, write_json


def design():
    anchor = next(case for case in cases() if case["case_id"] == "Y219")
    return [
        dict(
            anchor,
            case_id=f"{prefix}{i:03d}",
            series="clock probe",
            theta_deg=f"{angle:g}",
            host_courant_factor=str(factor),
        )
        for prefix, factor in (("H", 0.5), ("F", 1.0))
        for i, angle in enumerate(np.arange(45, 65.25, 0.5))
    ]


def report(folder, dest, pair_results=None):
    data = batch(folder)
    if set(data.case_id) != {job["case_id"] for job in design()}:
        raise ValueError("Incomplete Y219 follow-up")
    if data.complex_R_error.max() > 1e-9 or abs(data.balance_error).max() > 1e-6:
        raise ArithmeticError("Unresolved clock probe")
    anchor = batch(folder.parent / "transfer")
    keys = ["model", "pol", "calculation"]
    columns = ["co_re", "co_im", "cross_re", "cross_im", "P0", "P_other"]
    np.testing.assert_allclose(
        data[data.case_id == "H020"].sort_values(keys)[columns],
        anchor[anchor.case_id == "Y219"].sort_values(keys)[columns],
        rtol=0,
        atol=1e-11,
    )
    dest.mkdir(parents=True, exist_ok=True)
    if pair_results is not None:
        pair = batch(pair_results, pencil=True).sort_values(KEY).reset_index(drop=True)
        match = data[(data.calculation == "half-space") & data.case_id.isin(["H021", "F021"])]
        reference = match.sort_values(KEY).reset_index(drop=True)
        if not pair.double.all() or not pair[KEY + ["n"]].equals(reference[KEY + ["n"]]):
            raise ValueError("Missing or duplicated models in the independent clock check")
        np.testing.assert_allclose(pair.P0, reference.P0, atol=2e-14, rtol=0)
        pair.to_csv(dest / "clock_probe_check.csv", index=False)
        print("Two-period errors", pair[["double_r_error", "double_drive_error", "odd_max"]].max())
    data.sort_values(["case_id", *keys]).to_csv(
        dest / "clock_probe.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    part = data[(data.calculation == "half-space") & (data.pol == "TM")].sort_values("theta_deg")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    heading(
        fig,
        "Reflection near the largest planned loss",
        "TM, 6 cells per wavelength, 45° azimuth. Additional angles sampled after the planned sweep.",
        0.085,
    )
    fig.subplots_adjust(top=0.745, left=0.1, right=0.97, bottom=0.21, wspace=0.13)
    for ax, factor in zip(axes, (0.5, 1.0)):
        group = part[part.host_courant_factor == factor]
        for name, color in [("Whitney", INK), ("Combined", BLUE), ("Clock rule", TEAL)]:
            rows = group[group.model == name]
            if len(rows):
                ax.plot(
                    rows.theta_deg,
                    rows.total_dB,
                    color=color,
                    label="Fixed rows + reduced exchange" if name == "Combined" else name,
                )
        ax.set_title("Half Courant" if factor == 0.5 else "Full Courant", loc="left")
        ax.set_xticks([45, 50, 55, 60, 65])
        ax.set_xlabel("Incidence (degrees)")
        ax.axvline(55, color=MUTED, lw=0.8, ls="--")
        pick = group[group.model == ("Clock rule" if factor == 0.5 else "Combined")]
        print(
            factor,
            len(pick),
            "wins",
            (pick.gain_dB > 0).sum(),
            "worst",
            pick.gain_dB.min(),
            pick.loc[pick.gain_dB.idxmin(), "case_id"],
        )
    axes[0].set_ylabel("Total reflected power (dB)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.54, 0.017),
    )
    save(fig, dest, "clock_probe")


def check_pair(folder, output, keys=("H021", "F021")):
    """Recompute a selected pair with independent spatial and temporal solvers."""
    from . import bloch_check

    source = json.loads((folder / "manifest.json").read_text())
    jobs = {}
    for key in keys:
        path = folder / f"{key}.npz"
        if digest(path) != source["completed"][key]["raw_sha256"]:
            raise ValueError(f"Changed input {key}")
        jobs[key] = dict(case=source["jobs"][key], input=str(path))
    output.mkdir(parents=True, exist_ok=False)
    path = output / "manifest.json"
    m = dict(
        jobs=jobs,
        pid=os.getpid(),
        argv=sys.argv,
        start=time.time(),
        double=True,
        source=digest(Path(bloch_check.__file__)),
        completed={},
        failed={},
        status="running",
    )
    write_json(path, m)
    with ProcessPoolExecutor(2) as pool:
        tasks = {
            pool.submit(bloch_check.analyze, j["case"], Path(j["input"]), output, True): k
            for k, j in jobs.items()
        }
        for task in as_completed(tasks):
            key = tasks[task]
            try:
                m["completed"][key] = task.result()
                print(key, m["completed"][key], flush=True)
            except Exception as exc:
                m["failed"][key] = repr(exc)
            write_json(path, m)
    m.update(status="failed" if m["failed"] else "complete", end=time.time())
    write_json(path, m)
    if m["failed"]:
        raise ArithmeticError(m["failed"])
    batch(output, pencil=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", type=Path, help="Verify existing results and write figures")
    parser.add_argument("--check-pair", type=Path, help="Independent two-period output folder")
    parser.add_argument("--pair-results", type=Path, help="Verify the two-period runs in a report")
    args = parser.parse_args()
    if args.report:
        report(args.folder, args.report, args.pair_results)
    elif args.pair_results:
        parser.error("--pair-results requires --report")
    elif args.check_pair:
        check_pair(args.folder, args.check_pair)
    else:
        run(args.folder, design(), args.workers, 1e-8)
