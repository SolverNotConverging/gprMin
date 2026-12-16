"""Recheck the raw Stage D outputs and produce compact tables and plots."""

import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import dielectric_runtime as runtime
from . import sweep
from .dielectric_maps import plan
from .dielectric_score import extra, transition
from .material_box import CPW, residual


def load(path):
    return json.loads(path.read_text())


def plot(d, out):
    colors = dict(none="#334155", vacuum="#b44d25", free="#007a71", fixed="#6741b3")
    names = dict(none="Whitney", vacuum="Vacuum weights", free="Material fit", fixed="Fixed R")
    for er in (4, 9):
        fig, axes = plt.subplots(3, 2, figsize=(10, 9), sharex=True, sharey=True)
        for i, phi in enumerate((0, 22.5, 45)):
            for j, pol in enumerate(("TE", "TM")):
                ax = axes[i, j]
                x = d[
                    (d.er == er)
                    & (d.pol == pol)
                    & (d.host_cpw == 10)
                    & ((d.phi_deg == phi) | (d.theta_deg == 0))
                    & (d.theta_deg <= 75)
                ]
                for arm, color in colors.items():
                    g = x[x.arm == arm].sort_values("theta_deg")
                    assert len(g) == 16
                    ax.plot(
                        g.theta_deg,
                        g.reflection_dB,
                        label=names[arm],
                        color=color,
                        ls="--" if arm == "vacuum" else "-",
                        lw=1.5,
                        marker="o",
                        ms=2.6,
                    )
                ax.set_title(f"{pol}    φ = {phi}°", loc="left", fontsize=11)
                ax.grid(alpha=0.18)
                ax.spines[["top", "right"]].set_visible(False)
                ax.set_xticks(np.arange(0, 76, 15))
                if not j:
                    ax.set_ylabel("Reflected power (dB)")
                if i == 2:
                    ax.set_xlabel("Incidence angle (°)")
        fig.suptitle(
            f"εᵣ = {er}    /    10 local cells per wavelength    /    P3, r = 4", fontsize=15
        )
        fig.legend(
            *ax.get_legend_handles_labels(),
            ncol=4,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.96),
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.915))
        fig.savefig(out / f"er{er}.png", dpi=160)
        plt.close(fig)


def replay(root, out):
    """Verify both the Stage C comparison and all primary frozen map signatures."""
    path = root / "replay"
    manifest = load(path / "manifest.json")
    assert not manifest["failed"] and len(manifest["completed"]) == 117
    assert len(list(path.glob("*.npz"))) == 117
    for key, sha in manifest["completed"].items():
        assert sweep.digest(path / (key + ".npz")) == sha
    assert sweep.digest(path / "materials.csv") == manifest["csv_sha256"]

    def read(folder):
        return (
            pd.read_csv(folder / "materials.csv")
            .set_index(["case_id", "profile", "pol"])
            .sort_index()
        )

    a, b = read(path), read(sweep.REPO / "runs/dgtd_stage_c")
    assert a.index.is_unique and a.index.equals(b.index) and len(a) == 468
    for column in ("pooled", "propagates", "n"):
        assert a[column].equals(b[column])
    assert a.groupby("er").n.first().to_dict() == {1: 120, 4: 60, 9: 40}
    delta = (a.select_dtypes("number") - b.select_dtypes("number")).abs().max()
    assert delta.max() < 1e-7
    folder = root / "maps"
    maps = load(folder / "manifest.json")
    assert not maps["failed"] and len(maps["completed"]) == 384
    assert maps["plan"] == sweep.digest(folder / "plan.json")
    for c in plan():
        n = {4: 60, 9: 40}[c["er"]]
        key = c["case_id"]
        f = folder / f"{key}-{n}.npz"
        assert sweep.digest(f) == maps["completed"][key]
        with np.load(f) as z:
            assert json.loads(str(z["signature"])) == [c, n, 1e-8]
            assert bool(z["propagates"]) == bool(z["flux"].any())
    sweep.write_json(
        out / "replay.json",
        dict(cases=117, rows=len(a), max_abs=delta.to_dict(), plan_sha256=maps["plan"]),
    )


def planar(root, out):
    frames = []
    for name, design in [("scores", plan), ("extra", extra), ("transition", transition)]:
        folder = root / name
        m = load(folder / "manifest.json")
        assert m["fits"] == sweep.digest(runtime.FITS) and not m["failed"]
        cases = list(design())
        assert cases == load(folder / "plan.json")
        assert set(m["completed"]) == {c["case_id"] for c in cases}
        for key, sha in m["completed"].items():
            assert sweep.digest(folder / (key + ".npz")) == sha
        d = pd.read_csv(folder / "scores.csv.gz")
        assert d.groupby("case_id").size().eq(12 if name == "transition" else 8).all()
        assert (
            set(d.case_id) == set(m["completed"])
            and not d.duplicated(["case_id", "arm", "pol"]).any()
        )
        assert np.isfinite(d.select_dtypes("number")).all().all()
        assert d.balance.abs().max() < 1e-5 and d.strip_error.max() < 1e-8
        assert (d.global_factor == 1).all()
        np.testing.assert_allclose(d["T"] * np.sqrt(3 * d.er), 1)
        frames.append(d)
    plot(frames[0], out)
    d = pd.concat(frames, ignore_index=True)
    d.to_csv(out / "planar.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    d = d[d.pooled & d.propagates].copy()
    d["set"] = d.group.replace({"train": "primary", "validation": "primary"})
    result = []
    for (er, group, arm), g in d.groupby(["er", "set", "arm"]):
        worst = g.loc[g.gain_dB.idxmin()]
        result.append(
            dict(
                er=er,
                group=group,
                arm=arm,
                count=len(g),
                wins=int((g.gain_dB > 0).sum()),
                median_dB=g.gain_dB.median(),
                worst_dB=worst.gain_dB,
                worst_id=worst.case_id,
                worst_pol=worst.pol,
                worst_theta=worst.theta_deg,
                worst_phi=worst.phi_deg,
                worst_N=worst.host_cpw,
                worst_power=worst.power,
                median_power=g.power.median(),
                peak_power=g.power.max(),
                median_main=g.P_main.median(),
                min_main=g.P_main.min(),
                median_change_pp=g.gain_pp.median(),
                max_other=g.P_other.max(),
                alpha=worst.alpha,
                n=worst.n,
            )
        )
    pd.DataFrame(result).to_csv(out / "summary.csv", index=False)


def boxes(root, out):
    records = []
    for mode, count in [
        ("boxes", 96),
        ("electric_boxes", 24),
        ("control/p2r1", 60),
        ("control/p2r2", 60),
        ("gpu", 8),
        ("matched", 8),
        ("refine", 24),
    ]:
        paths = sorted((root / mode).glob("*/info.json"))
        assert len(paths) == count, (mode, len(paths))
        for path in paths:
            info = load(path)
            folder = path.parent
            arm = info["arm"]
            er = info["er"]
            is_refine = mode == "refine"
            if arm != "yee":
                source = out / "electric.json" if arm == "electric" else runtime.FITS
                rows = None if arm == "none" else load(source)["rows"][f"{er}-{arm}"]
                runtime.verify(folder / "run.h5", er, arm, rows)
                with h5py.File(folder / "run.h5") as h:
                    assert h["dgtd"].attrs["mesh_sha256"] == info["mesh"]
                    if rows is not None:
                        for field in ("E", "H"):
                            mass = h[f"dgtd/yee_storage/{field}_mass"][:]
                            assert np.isfinite(mass).all() and mass.min() > 0
                if mode == "matched":
                    assert info["n"] == {4: 60, 9: 40}[er]
            if is_refine:
                for name, sha in info.pop("sha256").items():
                    assert sweep.digest(folder / name) == sha
                records.append(dict(mode=mode, **info))
                continue
            assert sweep.digest(folder / "run.h5") == info["sha256"]
            fields = np.load(folder / "fields.npy")
            uniform = np.load(
                root
                / ("boxes" if mode == "electric_boxes" else mode)
                / (folder.name.rsplit("-", 1)[0] + "-yee")
                / "fields.npy"
            )
            r, p, mask = residual(fields, uniform)
            np.testing.assert_allclose(r, info.pop("residual"), rtol=1e-12)
            np.testing.assert_allclose(p, info.pop("power"), rtol=1e-12)
            assert all(info.pop("valid")) and mask.all()
            if mode == "gpu":
                cpu = np.load(root / "boxes" / folder.name / "fields.npy")
                info["cpu_error"] = np.linalg.norm(cpu - fields) / np.linalg.norm(cpu)
                assert info["cpu_error"] < 1e-9
            for n, v, power in zip(CPW, r, p):
                records.append(
                    dict(
                        mode="boxes" if mode == "electric_boxes" else mode,
                        **info,
                        cpw=n,
                        residual=v,
                        incident=power,
                    )
                )
    d = pd.DataFrame(records)
    for _, g in d[d.arm != "yee"].groupby(["mode", "er", "direction", "size", "order"]):
        assert g.arm.nunique() == (
            4 if g["mode"].iloc[0] in ("boxes", "control/p2r1", "control/p2r2") else 3
        ) and all(g[k].nunique() == 1 for k in ("dt", "n", "mesh"))
    d[d["mode"] == "refine"].dropna(axis=1, how="all").to_csv(out / "refine.csv", index=False)
    d[d["mode"] != "refine"].dropna(axis=1, how="all").to_csv(out / "boxes.csv", index=False)


def stability(root, out):
    results = []
    files = list((root / "cavity").glob("*/result.json")) + list(
        (root / "electric_screen").glob("*/result.json")
    )
    for f in sorted(files):
        steps, er, arm, name = f.parent.name.split("-")
        info = load(f)
        assert info["steps"] == int(steps)
        folder = next(k for k in f.parent.iterdir() if k.is_dir())
        base = folder / "dgtd_subgrid_p2"
        for ext, sha in info.pop("sha256").items():
            assert sweep.digest(base.with_suffix(ext)) == sha
        assert sweep.digest(folder / "mixed_flux.csv") == info.pop("mixed_sha256")
        assert sweep.digest(folder / "yee_flux.csv") == info.pop("flux_sha256")
        data = pd.read_csv(folder / "mixed_flux.csv")
        energy = pd.read_csv(base.with_suffix(".csv"))
        meta = load(base.with_suffix(".json"))
        source = out / "electric.json" if arm == "electric" else runtime.FITS
        rows = None if arm == "none" else load(source)["rows"][f"{er}-{arm}"]
        runtime.verify(base.with_suffix(".h5"), int(er), arm, rows)
        assert int(er) == meta["exterior_er"]
        assert meta["outcome"] == "completed" and energy.step.iloc[-1] == int(steps)
        assert (
            data.step.max() == int(steps) and np.isfinite(data.select_dtypes("number")).all().all()
        )
        assert np.isfinite(energy).all().all()
        assert info["max_drift"] < 5e-10
        post = energy[energy.time_s > meta["source_stop_s"] + 2 * info["host_dt"]]
        dg = post.dg_field_energy_J / post.modified_energy_J
        # Compare at fixed travel times and separately record the largest DG energy fraction.
        time = post.time_s / np.sqrt(float(er))
        early = post[(time >= 2e-9) & (time <= 6e-9)]
        late = post[time >= time.max() - 4e-9]
        info.update(
            dg_peak=dg.max(),
            dg_late=(late.dg_field_energy_J / late.modified_energy_J).median(),
            energy_late_early=late.exclusive_leapfrog_energy_J.median()
            / early.exclusive_leapfrog_energy_J.median(),
        )
        for phase in ("full", "half"):
            subset = data[data.phase == phase]
            for field in ("physical", "weighted"):
                flux = subset[subset.field == field]
                info[f"{phase}_{field}"] = flux.relative_change.max()
                info[f"{phase}_{field}_face"] = flux[flux.region == "face"].relative_change.max()
        results.append(dict(er=int(er), arm=arm, case=name, **info))
    table = pd.DataFrame(results)
    if not np.isfinite(table.select_dtypes("number")).all().all():
        raise ArithmeticError("Nonfinite stability metric")
    assert len(table) == 46
    for _, g in table.groupby(["steps", "er", "case"]):
        expected = {"none", "free", "fixed"}
        if g.steps.iloc[0] == 5000 and g.case.iloc[0] != "graded":
            expected.add("electric")
        assert set(g.arm) == expected
        assert all(g[k].nunique() == 1 for k in ("mesh", "host_dt", "n"))
    table.to_csv(out / "stability.csv", index=False)


def exploratory(root, out):
    folder = root / "electric"
    ledger = load(folder / "manifest.json")
    assert not ledger["failed"] and len(ledger["completed"]) == 318
    for key, sha in ledger["completed"].items():
        assert sweep.digest(folder / (key + ".npz")) == sha
    d = pd.read_csv(folder / "electric.csv.gz")
    assert len(d) == 318 * 8 and d.balance.abs().max() < 1e-5 and d.strip_error.max() < 1e-8
    d[(d.arm == "electric") | (d.group == "electric_holdout")].to_csv(
        out / "electric.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )
    rows = []
    reference = pd.read_csv(out / "refine.csv")
    for f in sorted((root / "electric_refine").glob("*/info.json")):
        info = load(f)
        er = info["er"]
        runtime.verify(
            f.parent / "run.h5",
            er,
            "electric",
            load(out / "electric.json")["rows"][f"{er}-electric"],
        )
        ctrl = reference[
            (reference.er == er) & (reference.scale == info["scale"]) & (reference.arm == "none")
        ].iloc[0]
        assert info["mesh"] == ctrl.mesh and info["n"] == ctrl.n
        for name, sha in info.pop("sha256").items():
            assert sweep.digest(f.parent / name) == sha
        rows.append(info)
    assert len(rows) == 6
    pd.DataFrame(rows).to_csv(out / "electric_refine.csv", index=False)


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    replay(root, out)
    planar(root, out)
    boxes(root, out)
    exploratory(root, out)
    stability(root, out)
