"""Validate Stage C raw files and produce compact tables and figures by experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.constants import c

from gprMax.dgtd.matching import SPATIAL
from . import material_sweep, sweep
from .charts import BLUE, BRICK, INK, MUTED, TEAL, heading, plt, save

METHODS = ("none", "spatial-only")
COLORS = {"none": INK, "spatial-only": TEAL, "yee": BLUE}
LABELS = {"none": "Whitney", "spatial-only": "Spatial matching", "yee": "Uniform Yee"}


def manifest(folder):
    data = json.loads((folder / "manifest.json").read_text())
    if (
        data["status"] != "complete"
        or data["failed"]
        or not data["jobs"]
        or data["completed"].keys() != data["jobs"].keys()
    ):
        raise ValueError(f"Incomplete batch {folder}")
    for path, stamp in data.get("sources", {}).items():
        relative = Path(path.replace(chr(92), "/"))
        current = sweep.REPO / relative
        if not current.is_file() or sweep.digest(current) != stamp:
            checked(folder.parent / "sources" / relative, stamp)
    return data


def checked(path, stamp):
    if sweep.digest(path) != stamp:
        raise ValueError(f"Changed output {path}")
    return path


def planar(root, dest):
    folder = root / "materials"
    meta = manifest(folder)
    np.testing.assert_array_equal(SPATIAL, meta["rows"])
    if meta["jobs"] != {q["case_id"]: q for q in material_sweep.plan()}:
        raise ValueError("Unexpected material sweep")
    checked(material_sweep.DATA / "planar_spectra.npz", meta["archive"])
    tab = pd.read_csv(checked(folder / "materials.csv", meta["csv_sha256"]))
    if (
        len(tab) != 4 * len(meta["jobs"])
        or not np.isfinite(tab.select_dtypes("number")).all().all()
    ):
        raise ValueError("Invalid material table")
    np.testing.assert_allclose(tab["T"], 1 / np.sqrt(3 * tab.er), rtol=1e-13)
    if not (tab.global_factor == 1).all() or tab.strip_error.max() >= 1e-8:
        raise ArithmeticError("Invalid clock or strip mismatch")
    for key, job in meta["jobs"].items():
        rows = tab[tab.case_id == key].set_index(["profile", "pol"])
        if not rows.index.is_unique or len(rows) != 4:
            raise ValueError(f"Incomplete polarization pair for {key}")
        for col, value in job.items():
            if col != "case_id" and not np.all(rows[col] == value):
                raise ValueError(f"Wrong {col} in {key}")
        with np.load(checked(folder / (key + ".npz"), meta["completed"][key])) as data:
            if not all(np.isfinite(data[k]).all() for k in data.files):
                raise ArithmeticError(f"Invalid phasors for {key}")
            for name in METHODS:
                q = rows.loc[name].loc[["TM", "TE"]]
                reflected = np.sum(abs(data[name + "_R"]) ** 2, axis=0)
                power = data[name + "_P"]
                np.testing.assert_allclose(reflected + power.sum(0), 1, atol=1e-5, rtol=0)
                np.testing.assert_allclose(10 * np.log10(reflected), q.reflection_dB, atol=1e-10)
                np.testing.assert_allclose(power[1:].sum(0), q.P_other, atol=1e-12)
                wave = material_sweep.modal.Wave(dict(job, host_courant_factor=job["local_factor"]))
                n = len(power)
                np.testing.assert_array_equal(q.n, [n, n])
                f = data[name + "_F"][0]
                scale = (
                    np.cos(wave.w * wave.t / (2 * n)) / np.cos(wave.w * wave.t / 2) / wave.target
                )
                main = np.sum((f.conj() * (data["flux"] @ f)).real, axis=0) * scale
                np.testing.assert_allclose(main, q.P_main, atol=1e-12)
                if name == "none":
                    baseline, p0 = reflected, main
                np.testing.assert_allclose(
                    10 * np.log10(baseline / reflected), q.gain_dB, atol=1e-10
                )
                np.testing.assert_allclose(100 * (main - p0), q.gain_pp, atol=1e-10)
    # Reused maps in vacuum provide a regression check against the original Stage B table.
    hist = pd.read_csv(sweep.REPO / "runs/dgtd_spatial/planar.csv.gz")
    vacuum = tab[tab.er == 1].copy()
    vacuum["model"] = vacuum.profile.map(dict(zip(METHODS, ("whitney", "candidate"))))
    old = hist.set_index(["case_id", "model", "pol"])
    idx = pd.MultiIndex.from_frame(vacuum[["source_case", "model", "pol"]])
    for col in ("reflection_dB", "P_main"):
        np.testing.assert_allclose(vacuum[col], old.loc[idx][col], rtol=0, atol=1e-8)
    tab.to_csv(dest / "materials.csv", index=False)
    # Both return polarizations are included in each power. Pool normal incidence once.
    candidates = tab[(tab.profile == METHODS[1]) & tab.pooled].copy()
    candidates["whitney"] = candidates.reflection_dB + candidates.gain_dB
    summary = []
    for er, group in candidates.groupby("er"):
        for cpw in (10, 8, 6, "all"):
            selected = group if cpw == "all" else group[group.host_cpw == cpw]
            q = selected[selected.propagates]
            summary.append(
                dict(
                    er=er,
                    cpw=cpw,
                    included=len(q),
                    cutoff=len(selected) - len(q),
                    improved=int((q.gain_dB > 0).sum()),
                    median_dB=q.gain_dB.median(),
                    worst_dB=q.gain_dB.min(),
                    improved_transmission=int((q.gain_pp > 0).sum()),
                    worst_transmission_pp=q.gain_pp.min(),
                    mean_transmission_pp=q.gain_pp.mean(),
                    whitney_mean_power_dB=10 * np.log10(np.mean(10 ** (q.whitney / 10))),
                    spatial_mean_power_dB=10 * np.log10(np.mean(10 ** (q.reflection_dB / 10))),
                )
            )
    stats = pd.DataFrame(summary)
    stats.to_csv(dest / "material_summary.csv", index=False)
    print(stats[stats.cpw == "all"].round(4).to_string(index=False))
    angle_figure(tab, dest)


def angle_figure(tab, dest):
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.088, right=0.98, top=0.77, bottom=0.16, hspace=0.21, wspace=0.14)
    heading(
        fig,
        "The vacuum fit loses its advantage in slower media",
        "10 cells per local wavelength   /   45° azimuth   /   full global Courant   /   P3 with four fine cubes per host edge",
        left=0.06,
    )
    for i, pol in enumerate(["TE", "TM"]):
        for j, er in enumerate([1, 4, 9]):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(f"εᵣ = {er}    ·    cₘ Δt / Δx = {1/np.sqrt(3*er):.3f}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{pol} reflection (dB)")
            if i:
                ax.set_xlabel("Incidence angle (°)")
            ax.set(
                xlim=(-2, 77),
                ylim=(-73, -8),
                xticks=[0, 15, 30, 45, 60, 75],
                yticks=range(-70, -9, 10),
            )
            for method, marker, style in zip(METHODS, ["o", "s"], ["--", "-"]):
                q = tab[
                    (tab.profile == method)
                    & (tab.host_cpw == 10)
                    & (tab.er == er)
                    & (tab.pol == pol)
                    & ((tab.phi_deg == 45) | (tab.theta_deg == 0))
                ].sort_values("theta_deg")
                if len(q) != 7 or not q.propagates.all():
                    raise ValueError("Missing angular samples")
                ax.plot(
                    q.theta_deg,
                    q.reflection_dB,
                    marker=marker,
                    ls=style,
                    lw=1.7,
                    color=COLORS[method],
                    label=LABELS[method],
                    markersize=4,
                )
            ax.text(0.04, 0.078, pol, transform=ax.transAxes, color=MUTED, weight="bold")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.983, 0.966),
    )
    fig.text(
        0.06,
        0.033,
        "Reflected power includes cross-polarization. The material is identical on both sides of one planar interface. Lines connect sampled angles.",
        color=MUTED,
    )
    save(fig, dest, "reflection_10cpw")


def storage_patch(path, level):
    """Apply a unit weighted normal flux to the actual four central face samples."""
    import h5py

    with h5py.File(path) as h:
        g = h["dgtd/yee_storage"]
        np.testing.assert_array_equal(g["rows"][:], SPATIAL)
        inverse = np.ones((3, *(h.attrs["nx_ny_nz"] + 1)))
        inverse.ravel()[g["H_ids"][:]] = g["H_fraction"][:] / g["H_mass"][:]
        samples = []
        for axis in range(3):
            for sign in (-1, 1):
                xyz = np.full((3, 4), 14 * level)
                xyz[axis] += sign * (level + np.arange(4))
                samples.append(inverse[(axis, *xyz)])
    factors = np.r_[2 * SPATIAL[0, 2], SPATIAL[1:, 2], 1.0]
    np.testing.assert_allclose(samples, np.tile(factors, (6, 1)), atol=1e-14, rtol=0)
    np.testing.assert_allclose((factors - 1) @ [0.5, 1, 1, 0.5], 0, rtol=0, atol=1e-14)
    return dict(
        scale=level,
        **{f"H{j}": x for j, x in enumerate(factors)},
        **{f"dH{j}": x for j, x in enumerate(np.diff(factors))},
    )


def convergence(root, dest):
    from . import mesh_convergence as mc

    folder = root / "divergence"
    meta = manifest(folder)
    records, samples = [], []
    for key, data in meta["completed"].items():
        path = folder / key
        for name, stamp in data["sha256"].items():
            checked(path / name, stamp)
        level, method = meta["jobs"][key]
        if data["scale"] != level or data["method"] != method or data["steps"] != 200 * level:
            raise ValueError("Incorrect refinement sequence")
        np.testing.assert_allclose(c * data["dt"] / data["dx"], 1 / np.sqrt(3), rtol=1e-10)
        with np.load(path / "probes.npz") as z:
            tick = np.arange(2, 201, 2) * level
            np.testing.assert_array_equal(tick, z["ticks"])
            uniform = mc.reference(level, tick, data["dt"])
            exact = mc.reference(level, tick, data["dt"], continuum=True)
            np.testing.assert_allclose(z["uniform"], uniform, atol=1e-12)
            np.testing.assert_allclose(z["exact"], exact, atol=1e-12)
            if method == "yee":
                np.testing.assert_allclose(z["actual"], uniform, rtol=0, atol=2e-10)
            for target, value in (("difference_to_yee", uniform), ("error_to_continuum", exact)):
                error = np.linalg.norm(z["actual"] - value) / np.linalg.norm(value)
                np.testing.assert_allclose(error, data[target], rtol=1e-11)
        out = {k: v for k, v in data.items() if k != "sha256"}
        if method == "spatial-only":
            samples.append(storage_patch(path / "run.h5", level))
        if method != "yee":
            table = pd.read_csv(path / "flux.csv", float_precision="round_trip")
            if set(table.region) != {"face", "edge", "rows", "outside", "exterior"}:
                raise ValueError("Incomplete partition")
            whole = table[table.region == "exterior"].set_index("tick")
            summed = table[table.region != "exterior"].groupby("tick").sum(numeric_only=True)
            np.testing.assert_allclose(whole[summed.columns], summed, rtol=1e-10, atol=1e-17)
            for region, part in table.groupby("region"):
                np.testing.assert_array_equal(part.tick, tick)
                for column, label in [("div2", region), ("weighted2", region + "_weighted")]:
                    value = np.sqrt(part[column].sum() / part.h2.sum())
                    np.testing.assert_allclose(value, data[label], atol=1e-15, rtol=1e-10)
                    if column == "weighted2" and not value < 1e-10:
                        raise ArithmeticError("Weighted divergence does not close")
                out[region + "_per_m"] = data[region] / data["dx"]
        records.append(out)
    tab = pd.DataFrame(records).sort_values(["scale", "method"])
    if len(tab) != 12 or not all(tab.groupby("scale").mesh.nunique() == 1):
        raise ValueError("Unpaired refinement study")
    tab.to_csv(dest / "refinement.csv", index=False)
    pd.DataFrame(samples).to_csv(dest / "normal_flux.csv", index=False)
    print(
        tab[
            [
                "scale",
                "method",
                "difference_to_yee",
                "error_to_continuum",
                "face",
                "exterior",
                "exterior_per_m",
            ]
        ].to_string(index=False)
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.3, 4.6))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.68, bottom=0.245, wspace=0.32)
    heading(
        fig,
        "What changes under mesh refinement?",
        "Same 84 mm vacuum cavity, 6 mm DG box, smooth initial field and observation times at every resolution",
        left=0.055,
    )
    for i, (ax, title, metric) in enumerate(
        zip(
            axes,
            ["Exterior E vs uniform Yee", "At the interface faces", "Across the Yee exterior"],
            ["difference_to_yee", "face", "exterior"],
        )
    ):
        for profile in METHODS:
            q = tab[tab.method == profile]
            ax.plot(
                q.scale,
                100 * q[metric],
                label=LABELS[profile],
                color=COLORS[profile],
                marker="s" if profile == METHODS[1] else "o",
                ls="-" if profile == METHODS[1] else "--",
            )
        ax.set(
            title=title,
            xticks=[1, 2, 3, 4],
            xticklabels=["3", "1.5", "1", "0.75"],
            xlabel="Yee spacing (mm)",
            ylabel="Relative L2 error (%)" if i == 0 else "Cell flux residual (%)",
        )
        ax.set_ylim(bottom=-0.025 * ax.get_ylim()[1])
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.987, 0.97),
    )
    fig.text(
        0.055,
        0.044,
        "Flux residual uses the unweighted H field at a common time, scaled by the cell width. Its dimensional divergence norm is reported separately.",
        fontsize=8.7,
        color=MUTED,
    )
    save(fig, dest, "refinement")


def cavities(root, dest):
    from . import flux_closure

    rows, traces = [], {}
    for folder in (root / "long_stage_b", root / "long_whitney"):
        meta = manifest(folder)
        if (meta["steps"], meta["interval"]) != (500000, 250):
            raise ValueError("Wrong long run")
        for key, info in meta["completed"].items():
            table = flux_closure.read(folder, None, key, meta)
            name, method = meta["jobs"][key]["case"], meta["jobs"][key]["method"]
            np.testing.assert_allclose(c * info["host_dt"] / 0.003, 1 / np.sqrt(3), rtol=1e-10)
            full = table[table.phase == "full"]
            field = full[full.field == "physical"]
            weighted = full[full.field == "weighted"]
            row = dict(
                case=name,
                method=method,
                max_weighted=weighted.relative_change.max(),
                phase_difference=table.phase_difference.max(),
                **{
                    k: v
                    for k, v in info.items()
                    if k not in ("sha256", "mixed_sha256", "flux_sha256")
                },
            )
            row.update(field.groupby("region").relative_change.max().to_dict())
            rows.append(row)
            energy = pd.read_csv(folder / key / "dgtd_subgrid_p2.csv", float_precision="round_trip")
            post = energy[energy.time_s >= 2e-9]
            reference = post[post.time_s <= 6e-9].modified_energy_J.median()
            traces[name, method] = (post.step, post.modified_energy_J / reference - 1)
    table = pd.DataFrame(rows).sort_values(["case", "method"])
    for name in ("vacuum", "loaded"):
        q = table[table.case == name]
        if (
            len(q) != 2
            or set(q.method) != set(METHODS)
            or q.mesh.nunique() != 1
            or q.host_dt.nunique() != 1
        ):
            raise ArithmeticError("Unpaired cavity")
    table.to_csv(dest / "cavities.csv", index=False)
    print(
        table[
            ["case", "method", "n", "max_drift", "field_ratio", "max_weighted", "face", "rows"]
        ].to_string(index=False)
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.4), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.973, top=0.69, bottom=0.235, wspace=0.12)
    heading(
        fig,
        "Energy drift over 500,000 full Yee steps",
        "Double precision on CUDA   /   one sample every 250 steps   /   source-free record from 2 ns",
        left=0.063,
    )
    for ax, name in zip(axes, ["vacuum", "loaded"]):
        for method in METHODS:
            steps, drift = traces[name, method]
            ax.plot(
                steps / 1000,
                drift * 1e15,
                color=COLORS[method],
                alpha=0.82,
                lw=0.75,
                label=LABELS[method],
            )
        ax.set(title=name.capitalize() + " cavity", xlabel="Yee steps (thousands)", xlim=(0, 500))
    axes[0].set_ylabel("Relative drift (×10⁻¹⁵)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.958),
    )
    fig.text(
        0.063,
        0.04,
        "Modified leapfrog energy relative to its median over 2–6 ns. The loaded cavity has a vacuum interface around the interior dielectric.",
        fontsize=8.7,
        color=MUTED,
    )
    save(fig, dest, "cavities")


def guard_replay(root, dest):
    """Compare the allowed loaded box after the guard with the pre-guard CUDA history."""
    import h5py
    from . import flux_closure

    key = "loaded-spatial-only"
    first, second = root / "long_stage_b", root / "guard_loaded"
    baseline, replay = manifest(first), manifest(second)
    before, after = [m["completed"][key] for m in (baseline, replay)]
    for field in ("n", "mesh", "host_dt", "tets"):
        if before[field] != after[field]:
            raise ValueError(f"Changed {field} in the material check")
    if (before["backend"], after["backend"], after["steps"]) != ("CUDA", "OpenMP", 1600):
        raise ValueError("Unexpected replay")
    flux_closure.read(second, None, key, replay)
    fields = []
    for folder, item in ((first, before), (second, after)):
        path = checked(folder / key / "dgtd_subgrid_p2.h5", item["sha256"][".h5"])
        with h5py.File(path) as h:
            fields.append(
                np.array(
                    [
                        h[f"rxs/{rx}/{component}"][:1600]
                        for rx in ("rx1", "rx2")
                        for component in ("Ex", "Ey", "Ez")
                    ]
                )
            )
    ref, actual = fields
    error = np.linalg.norm(actual - ref) / np.linalg.norm(ref)
    if not error < 1e-9:
        raise ArithmeticError("Loaded cavity fields changed")
    result = dict(
        mesh=after["mesh"],
        n=after["n"],
        steps=after["steps"],
        drift=after["max_drift"],
        relative_probe_error=error,
    )
    sweep.write_json(dest / "loaded_replay.json", result)
    print("Loaded CPU replay vs CUDA", error)


def boxes(root, dest):
    from . import material_box as experiment

    folder = root / "boxes_full"
    meta = manifest(folder)
    records = []
    for er in (1, 4, 9):
        for direction in experiment.ANGLES:
            pair = {}
            for method in ("yee", *METHODS):
                key = f"er{er}-{direction}-{method}"
                info = meta["completed"][key]
                path = checked(folder / key / "run.h5", info["sha256"])
                check, sample = experiment.read(path, er, method)
                if any(info[k] != v for k, v in check.items()) or info["direction"] != direction:
                    raise ValueError(f"Metadata mismatch {key}")
                if method == "yee":
                    incident = sample
                err, power, mask = experiment.residual(sample, incident)
                for name, array in (("valid", mask), ("power", power), ("error", err)):
                    np.testing.assert_allclose(array, info[name], rtol=1e-10, atol=0)
                if method != "yee":
                    pair[method] = err
                    if method == METHODS[0]:
                        control = info
                    elif any(info[k] != control[k] for k in ["mesh", "n", "steps", "dt"]):
                        raise ValueError("Unpaired material box")
            for i, cpw in enumerate(experiment.CPW):
                before, after = [pair[p][i] for p in METHODS]
                records.append(
                    dict(
                        er=er,
                        direction=direction,
                        cpw=cpw,
                        n=info["n"],
                        steps=info["steps"],
                        whitney=before,
                        spatial=after,
                        gain_dB=20 * np.log10(before / after),
                        field_power=power[i],
                        valid=mask[i],
                        mesh=info["mesh"],
                    )
                )
    table = pd.DataFrame(records)
    if len(table) != 36 or not np.isfinite(table.select_dtypes("number")).all().all():
        raise ValueError("Incomplete transient comparison")
    table.to_csv(dest / "material_boxes.csv", index=False)
    print(
        table.groupby("er").gain_dB.agg(["size", "min", "median", "max", lambda x: (x > 0).sum()])
    )


def sphere_data(folder):
    from . import finite_report, scattering, spatial_boxes

    meta = manifest(folder)
    runs, data = finite_report.load(folder)
    if len(runs) != (39 if folder.name == "clearance" else 15):
        raise ValueError("Incomplete scattering plan")
    rows = []
    for key, info in runs.items():
        if info["method"] != METHODS[1]:
            continue
        case = scattering.Case(**info["case"])
        ref = finite_report.label(case) + "-none"
        control = runs[ref]
        if info["n"] != control["n"]:
            raise ValueError("Different DG clocks")
        values = []
        for k in (ref, key):
            v = runs[k]
            if v != meta["completed"][k]:
                raise ValueError("Metadata mismatch")
            spatial_boxes.verify(
                folder / k, case, v["method"], Path(v["mesh_file"]), None if k == ref else control
            )
            d = data[k]
            if case.target == "pec":
                theory = d["mie"].reshape(len(case.freq), -1)
                value = scattering.rms_error(d["rcs"][:, : theory.shape[1]], theory)
            else:
                value = finite_report.integrate(d)
                uniform = finite_report.integrate(data[finite_report.ref_key(case)])
                if np.any(uniform > value * 1e-10):
                    raise ValueError("Uniform control above noise threshold")
            if not np.isfinite(value).all() or np.any(value <= 0):
                raise ValueError("Invalid scattering data")
            values.append(value)
        for i, freq in enumerate(case.freq):
            before, after = [v[i] for v in values]
            rows.append(
                dict(
                    series=folder.name,
                    gap_mm=round(1e3 * (case.half * case.spacing - scattering.RADIUS), 6),
                    direction=case.direction,
                    psi=case.psi,
                    cpw=round(c / (case.spacing * freq)),
                    target=case.target,
                    quantity="relative_L2_rcs" if case.target == "pec" else "integrated_m2",
                    whitney=before,
                    spatial=after,
                    improved=after < before,
                    ratio=after / before,
                    tets=info["tets"],
                    n=info["n"],
                    mesh=info["mesh"],
                    steps=info["steps"],
                    whitney_fields=control["sha256"]["fields.npz"],
                    spatial_fields=info["sha256"]["fields.npz"],
                )
            )
    return pd.DataFrame(rows)


def sphere_batch(root, dest, name):
    tab = sphere_data(root / name)
    tab.to_csv(dest / (name + ".csv"), index=False)
    for gap, q in tab.groupby("gap_mm"):
        group = q[q.target == "pec"]
        ghost = q[q.target == "ghost"]
        print(
            name,
            gap,
            "mm",
            group.improved.sum(),
            "/",
            len(group),
            "errors (%)",
            *(round(100 * np.sqrt((group[k] ** 2).mean()), 3) for k in ("whitney", "spatial")),
            "ghost wins",
            ghost.improved.sum(),
            "/",
            len(ghost),
        )
        print(
            group[~group.improved][["direction", "psi", "cpw", "whitney", "spatial"]].to_string(
                index=False
            )
        )
    if name == "clearance":
        sphere_figure(tab, dest)


def sphere_figure(tab, dest):
    from matplotlib.ticker import NullLocator
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(11.7, 5.9), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.978, top=0.76, bottom=0.22, wspace=0.11)
    heading(
        fig,
        "PEC sphere accuracy by clearance and illumination",
        "5 mm host cells   /   P2 DGTD   /   16 mm sphere radius   /   relative angular error against Mie theory",
        left=0.055,
    )
    ticks = [5, 10, 20, 40, 80, 160]
    locations = [10, 9, 8, 6, 5, 4, 2, 1, 0]
    for ax, (gap, group) in zip(axes, tab[tab.target == "pec"].groupby("gap_mm")):
        ax.set_title(f"{gap:g} mm gap")
        ax.set_xscale("log")
        ax.set(
            xlim=(4.3, 212),
            ylim=(-0.65, 10.7),
            yticks=locations,
            yticklabels=["10", "8", "6"] * 3,
            xticks=ticks,
            xticklabels=ticks,
        )
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Relative error (%)")
        ax.grid(False, axis="y")
        for y in (3, 7):
            ax.axhline(y, color="#d9e0e8", lw=0.7)
        for j, (direction, caption) in enumerate(
            [("axial", "Axial 90°"), ("face", "Face 90°"), ("body", "Body 0°")]
        ):
            q = group[group.direction == direction].sort_values("cpw", ascending=False)
            if list(q.cpw) != [10, 8, 6]:
                raise ValueError("Missing sphere frequency")
            if ax == axes[0]:
                ax.text(
                    -0.16,
                    9 - 4 * j,
                    caption,
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=9,
                    weight="bold",
                )
            for i, item in enumerate(q.itertuples()):
                y = 10 - 4 * j - i
                a, b = 100 * item.whitney, 100 * item.spatial
                ax.plot([a, b], [y + 0.105, y - 0.105], color="#a7b3c5", lw=1.9)
                ax.plot(a, y + 0.105, "o", color=INK, markersize=5.1)
                ax.plot(b, y - 0.105, "s", color=TEAL if item.improved else BRICK, markersize=5.1)
    legend = [
        Line2D([], [], ls="", marker=mark, color=color, label=text, markersize=6)
        for mark, color, text in [
            ("o", INK, "Whitney"),
            ("s", TEAL, "Matched, lower error"),
            ("s", BRICK, "Matched, higher error"),
        ]
    ]
    fig.legend(
        handles=legend,
        loc="upper right",
        bbox_to_anchor=(0.986, 0.964),
        ncol=3,
        columnspacing=1.1,
        handletextpad=0.28,
        fontsize=8.6,
    )
    fig.text(
        0.055,
        0.08,
        "Rows give cells per wavelength. Each pair shares a tetrahedral mesh and time step. The error axis is logarithmic.",
        color=MUTED,
    )
    fig.text(
        0.055,
        0.041,
        "Changing clearance also changes the mesh. At 14 mm and six cells per wavelength, the axial error fell from 174.8% to 74.4%.",
        color=MUTED,
    )
    save(fig, dest, "clearance")


def clearance(root, dest):
    sphere_batch(root, dest, "clearance")


def refined(root, dest):
    sphere_batch(root, dest, "refined")


def vacuum(root, dest):
    """Replot the dense archived vacuum sweep, cross-checking the overlaps with Stage C."""
    history = pd.read_csv(sweep.REPO / "runs/dgtd_spatial/planar.csv.gz")
    q = history[
        (history.group == "full")
        & history.model.isin(["whitney", "candidate"])
        & history.host_cpw.isin([6, 8, 10])
        & (history.theta_deg <= 75)
    ].copy()
    data = q[q.model == "candidate"].copy()
    data["whitney_dB"] = data.reflection_dB + data.gain_dB
    data["spatial_dB"] = data.reflection_dB
    keys = ["case_id", "pol"]
    original = q[q.model == "whitney"].set_index(keys)
    np.testing.assert_allclose(
        data.whitney_dB,
        original.loc[pd.MultiIndex.from_frame(data[keys])].reflection_dB,
        atol=1e-10,
        rtol=0,
    )
    if not ((q.host_courant_factor == 1) & (q.dg_order == 3) & (q.fine_cubes_per_host == 4)).all():
        raise ValueError("Unpaired clock or resolution")
    folder = root / "materials"
    m = manifest(folder)
    check = pd.read_csv(checked(folder / "materials.csv", m["csv_sha256"]))
    overlap = check[(check.er == 1) & (check.profile == METHODS[1])]
    reused = data.set_index(keys).loc[pd.MultiIndex.from_frame(overlap[["source_case", "pol"]])]
    np.testing.assert_allclose(overlap.reflection_dB, reused.spatial_dB, atol=1e-8, rtol=0)
    np.testing.assert_allclose(overlap.gain_dB, reused.gain_dB, atol=1e-8, rtol=0)
    cols = [
        "case_id",
        "host_cpw",
        "pol",
        "theta_deg",
        "phi_deg",
        "pooled",
        "full_fit_sample",
        "whitney_dB",
        "spatial_dB",
        "gain_dB",
        "gain_pp",
    ]
    data[cols].to_csv(dest / "vacuum_stage_b.csv", index=False)
    pooled = data[data.pooled]
    if len(pooled) != 273 or len(overlap) != 78:
        raise ValueError("Missing vacuum comparisons")
    print(pooled.groupby("host_cpw").gain_dB.agg(["size", "min", "median", "max"]))
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.084, right=0.974, top=0.77, bottom=0.16, hspace=0.21, wspace=0.14)
    heading(
        fig,
        "Numerical reflection at one vacuum interface",
        "Full Courant   /   cubic Yee host   /   P3 DGTD with four fine cubes per host edge   /   both reflected polarizations included",
        left=0.055,
    )
    for i, pol in enumerate(["TE", "TM"]):
        for j, cpw in enumerate([10, 8, 6]):
            ax = axes[i, j]
            p = data[(data.pol == pol) & (data.host_cpw == cpw)]
            if not i:
                ax.set_title(f"{cpw} cells per wavelength")
            else:
                ax.set_xlabel("Incidence angle (°)")
            if not j:
                ax.set_ylabel(f"{pol} reflection (dB)")
            ax.set(
                xlim=(-1, 76),
                ylim=(-66, -3),
                xticks=[0, 15, 30, 45, 60, 75],
                yticks=range(-60, -4, 10),
            )
            for name, col, ls in zip(METHODS, ["whitney_dB", "spatial_dB"], ["--", "-"]):
                group = p.pivot(index="theta_deg", columns="phi_deg", values=col)
                if group.shape != (16, 3) or group.iloc[1:].isna().any().any():
                    raise ValueError("Incomplete dense sweep")
                group.loc[0] = group.loc[0, 0]
                ax.fill_between(
                    group.index,
                    group.min(axis=1),
                    group.max(axis=1),
                    color=COLORS[name],
                    alpha=0.15,
                    linewidth=0,
                )
                ax.plot(
                    group.index,
                    group[45],
                    ls=ls,
                    color=COLORS[name],
                    label=LABELS[name],
                    marker="o" if name == "none" else "s",
                    markersize=2.9,
                )
            ax.text(0.035, 0.065, pol, transform=ax.transAxes, weight="bold", color=MUTED)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.983, 0.966),
    )
    fig.text(
        0.055,
        0.03,
        "Lines show 45° azimuth. Shading spans the three sampled azimuths (0°, 22.5°, 45°). Source is the archived Stage B sweep.",
        color=MUTED,
    )
    save(fig, dest, "vacuum")


def timing(root, dest):
    import h5py

    rows = []
    for device in ("cpu", "gpu"):
        folder = root / f"cost_{device}"
        data = manifest(folder)
        for key, item in data["completed"].items():
            job = data["jobs"][key]
            if json.loads((folder / key / "timing.json").read_text()) != item:
                raise ValueError("Timing record does not match manifest")
            cells = job["cells"]
            if (
                item["method"] != job["method"]
                or item["cells"] != cells
                or not item["frozen"]
                or item["backend"] != {"cpu": "CPU", "gpu": "CUDA"}[device]
            ):
                raise ValueError("Timing method mismatch")
            checked(folder / f"mesh-{cells}.npz", item["mesh_file_sha256"])
            with h5py.File(folder / key / "timed.h5") as h:
                a = h["dgtd"].attrs
                if (
                    a["mesh_sha256"] != item["mesh"]
                    or a["interface_matching"] != item["method"]
                    or 2 * a["substeps_per_half_step"] != item["n"]
                    or h.attrs["Iterations"] != item["steps"] + item["warmup"]
                ):
                    raise ValueError("Invalid timing metadata")
            np.testing.assert_allclose(c * item["host_dt"] / 0.003, 1 / np.sqrt(3), rtol=1e-10)
            if not (
                item["step_ms"] > 0 and np.isfinite(item["final_norm"]) and item["final_norm"] > 0
            ):
                raise ArithmeticError("Invalid timing state")
            if not job["trial"] or item["method"] != "spatial-only":
                continue
            base = data["completed"][f"box{cells}-{job['trial']}-none"]
            for k in (
                "mesh",
                "mesh_file_sha256",
                "n",
                "host_dt",
                "tets",
                "cpus",
                "steps",
                "warmup",
            ):
                if base[k] != item[k]:
                    raise ValueError(f"Unpaired timing field {k}")
            rows.append(
                dict(
                    backend=item["backend"],
                    cells=cells,
                    trial=job["trial"],
                    tets=item["tets"],
                    steps=item["steps"],
                    n=item["n"],
                    mesh=item["mesh"],
                    whitney_ms=base["step_ms"],
                    spatial_ms=item["step_ms"],
                    pct=100 * (item["step_ms"] / base["step_ms"] - 1),
                    whitney_setup_s=base["setup_s"],
                    spatial_setup_s=item["setup_s"],
                    whitney_rss_mib=base["peak_rss_mib"],
                    spatial_rss_mib=item["peak_rss_mib"],
                    extra_lookup_bytes=item["extra_lookup_bytes"] - base["extra_lookup_bytes"],
                    whitney_final_norm=base["final_norm"],
                    spatial_final_norm=item["final_norm"],
                )
            )
    table = pd.DataFrame(rows).sort_values(["backend", "cells", "trial"])
    if len(table) != 20 or table.groupby("cells").mesh.nunique().max() != 1:
        raise ValueError("Missing timing repeats or inconsistent meshes")
    table.to_csv(dest / "timing.csv", index=False)
    print(table.groupby(["backend", "cells"]).pct.agg(["size", "min", "median", "max"]))


REPORTS = {
    "planar": planar,
    "convergence": convergence,
    "cavities": cavities,
    "guard": guard_replay,
    "boxes": boxes,
    "clearance": clearance,
    "refined": refined,
    "vacuum": vacuum,
    "timing": timing,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--sections", choices=REPORTS, nargs="+", default=list(REPORTS))
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    for name in args.sections:
        REPORTS[name](args.root, args.dest)


if __name__ == "__main__":
    main()
