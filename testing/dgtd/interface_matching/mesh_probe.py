"""Probe the full-Courant TM reversal at Y090 when P3 is refined from r=4 to 5."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import modal, sweep
from .charts import BLUE, MUTED, ORANGE, TEAL, heading, plt, save
from .clock_probe import check_pair
from .planar_report import KEY, batch, table

ANCHOR = sweep.cases()[89]
CENTER = ["R4A10", "R5A10", "R6A10"]
# A common n=180 is safe for all three meshes. Also vary n *only*
# on the mesh where the change of sign was first observed.
CLOCKS = [(4, 180)] + [(5, n) for n in (152, 156, 160, 170, 180, 200, 240, 300, 450)]
SOLVE = sweep.solve


def design(experiment):
    if ANCHOR["case_id"] != "Y090":
        raise ValueError("Y090 anchor changed")

    def job(key, r, theta=65, cpw=8):
        return dict(
            ANCHOR,
            case_id=key,
            series="mesh probe",
            fine_cubes_per_host=str(r),
            theta_deg=f"{theta:g}",
            host_cpw=f"{cpw:g}",
        )

    if experiment == "clock":
        return [job(f"R{r}N{n}", r) for r, n in CLOCKS]
    anchors = [job(k, r) for k, r in zip(CENTER, (4, 5, 6))]
    if experiment == "eta":
        return anchors
    angle = [
        job(f"R{r}A{i:02}", r, theta=60 + i / 2) for i in range(21) if i != 10 for r in (4, 5, 6)
    ]
    frequency = [
        job(f"R{r}F{i:02}", r, cpw=7.5 + i / 20) for i in range(21) if i != 10 for r in (4, 5, 6)
    ]
    return anchors + angle + frequency


def slower_clock(folder, case, eta):
    """Use more fine steps without fitting or changing the host or the cap."""
    count = int(case["case_id"].split("N")[1])
    native = modal.clock

    def safe(wave, rows, scale):
        n, alpha, bound = native(wave, rows, scale)
        if count < n or count % 2:
            raise ValueError("Unsafe fine step in resolution control")
        return count, alpha, bound

    with patch.object(modal, "clock", safe):
        return SOLVE(folder, case, eta)


def read(folder, experiment):
    design_jobs = {job["case_id"]: job for job in design(experiment)}
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["jobs"] != design_jobs:
        raise ValueError(f"Unexpected design in {folder}")
    data = batch(folder)
    if (
        data.complex_R_error.max() > 1e-9
        or data.balance_error.abs().max() > 1e-6
        or data.near_null.any()
    ):
        raise ArithmeticError("Insufficient precision for Y090 scan")
    if not (data.eta == (1e-9 if experiment == "eta" else 1e-8)).all():
        raise ValueError("Changed regularizer")
    result = data[data.calculation == "half-space"].copy()
    for key, group in result.groupby("case_id"):
        expected = int(key.split("N")[1]) if experiment == "clock" else 30 * int(key[1])
        if set(group.n) != {expected}:
            raise ValueError(f"Wrong realized clock for {key}")
        with np.load(folder / f"{key}.npz", allow_pickle=False) as raw:
            for model, part in group.groupby("model"):
                power = raw[f"half-space_{model}_power"]
                for j, pol in enumerate(("TM", "TE")):
                    idx = part[part.pol == pol].index
                    peak = 1 + np.argmax(power[1:, j])
                    result.loc[idx, "bin_8_power"] = power[8, j]
                    result.loc[idx, "peak_other_bin"] = peak
                    result.loc[idx, "peak_other_power"] = power[peak, j]
    result["experiment"] = experiment
    return result


def plot(frame, dest):
    tm = frame[(frame.pol == "TM") & (frame.experiment == "scan")]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.45), sharex="col", sharey="row")
    heading(
        fig,
        "Y090  ·  A mesh-sensitive minimum in Whitney reflection",
        "TM at full Courant and 45° azimuth. Each point uses the numerical incidence direction and its resolved clock.",
    )
    fig.subplots_adjust(top=0.80, left=0.10, bottom=0.16, right=0.97, hspace=0.22, wspace=0.13)
    for i, (variable, other, center, other_value, label, title) in enumerate(
        [
            ("theta_deg", "host_cpw", 65, 8, "Incidence (degrees)", "8 cells per wavelength"),
            ("host_cpw", "theta_deg", 8, 65, "Host cells per wavelength", "65° incidence"),
        ]
    ):
        a, b = axes[:, i]
        a.set_title(title, loc="left")
        b.set_xlabel(label)
        for ax in (a, b):
            ax.axvline(center, ls=":", color=MUTED, lw=1)
        for r, color, marker, ls in [
            (4, BLUE, "o", "-"),
            (5, ORANGE, "s", "--"),
            (6, TEAL, "^", ":"),
        ]:
            subset = tm[(tm[other] == other_value) & (tm.fine_cubes_per_host == r)]
            base = subset[subset.model == "Whitney"].sort_values(variable)
            chosen = subset[subset.model == ("Combined" if r == 4 else "Clock rule")].sort_values(
                variable
            )
            if len(base) != 21 or len(chosen) != 21:
                raise ValueError("Incomplete Y090 curve")
            options = dict(color=color, marker=marker, ms=3.5, mfc="white", ls=ls, label=f"r = {r}")
            a.plot(base[variable], base.total_dB, **options)
            b.plot(chosen[variable], chosen.total_dB, **options)
    axes[0, 0].set_ylabel("Whitney return (dB)")
    axes[1, 0].set_ylabel("Three-row return (dB)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.52, 0.03),
        ncol=3,
    )
    save(fig, dest, "mesh_probe")


def report(root, dest, scan_batch):
    scan = read(root / scan_batch, "scan")
    clock = read(root / "mesh-probe-clock", "clock")
    eta = read(root / "mesh-probe-eta", "eta")
    check = batch(root / "mesh-probe-pair", pencil=True).sort_values(KEY).reset_index(drop=True)
    sub = scan[scan.case_id.isin(CENTER[1:])].sort_values(KEY).reset_index(drop=True)
    if not check.double.all() or not check[KEY + ["n"]].equals(sub[KEY + ["n"]]):
        raise ValueError("Incomplete two-period confirmation")
    np.testing.assert_allclose(check.P0, sub.P0, rtol=0, atol=2e-14)
    original = pd.concat(
        [table(dest / "planar.csv.gz"), table(dest / "mesh_controls.csv.gz")], ignore_index=True
    )
    reference = original[(original.case_id == "Y090") & (original.calculation == "half-space")]
    fields = ["co_re", "co_im", "cross_re", "cross_im", "P0", "P_other", "n", "alpha"]
    sort = ["fine_cubes_per_host", "model", "pol"]
    center = scan[scan.case_id.isin(CENTER)].sort_values(sort)
    np.testing.assert_allclose(
        center[fields], reference.sort_values(sort)[fields], rtol=0, atol=1e-11
    )
    print("Y090 two-period discrepancy", check.double_r_error.max())
    print(
        "Max gain change under reduced damping",
        abs(center.gain_dB.to_numpy() - eta.sort_values(sort).gain_dB.to_numpy()).max(),
    )
    data = pd.concat([scan, eta, clock], ignore_index=True)
    if not np.isfinite(data.select_dtypes("number")).all().all():
        raise ArithmeticError("Nonfinite mesh probe")
    tm = data[
        (data.pol == "TM")
        & (data.model == np.where(data.fine_cubes_per_host == 4, "Combined", "Clock rule"))
    ]
    print(
        tm.groupby(["experiment", "fine_cubes_per_host"]).gain_dB.agg(
            ["count", "min", "median", "max", lambda x: (x < 0).sum()]
        )
    )
    data.sort_values(["experiment", *KEY]).to_csv(
        dest / "mesh_probe.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    check.to_csv(dest / "mesh_probe_check.csv", index=False)
    plot(data, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scan-batch", default="mesh-probe-scan")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run", choices=("scan", "clock", "eta", "pair"))
    modes.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        return report(args.root, args.report, args.scan_batch)
    output = args.root / (args.scan_batch if args.run == "scan" else "mesh-probe-" + args.run)
    if args.run == "pair":
        return check_pair(args.root / args.scan_batch, output, keys=CENTER[1:])
    with patch.object(sweep, "solve", slower_clock if args.run == "clock" else SOLVE):
        sweep.run(output, design(args.run), args.workers, 1e-9 if args.run == "eta" else 1e-8)


if __name__ == "__main__":
    main()
