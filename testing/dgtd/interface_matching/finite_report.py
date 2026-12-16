"""Verify measured HDF5 fields and compare finite targets and matched empty boxes."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import h5py
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from .charts import COLORS, LABELS, MUTED, ORANGE, heading, plt, save
from .scatter_batch import inspect, label
from .scattering import ANGLE, Case, CUTS, read_result, rms_error

FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
METHODS = ("none", "three-row")
DIR = {"axial": "Axial", "face": "Face diagonal", "body": "Body diagonal"}


def verify_mesh(path, case, info):
    """Test the actual geometry and clock in each HDF5 file against the shared input."""
    with h5py.File(path / "run.h5") as h:
        if info["method"] == "yee":
            if "dgtd" in h:
                raise ValueError("Uniform reference contains a DG region")
            return
        dg = h["dgtd"]
        a = dg.attrs
        if (
            a["mesh_sha256"] != info["mesh"]
            or a["tetrahedra"] != info["tets"]
            or a["dt"] != info["fine_dt"]
            or 2 * a["substeps_per_half_step"] != info["n"]
            or a["match_yee"] != (case.mesh == "aligned")
            or a["backend"] != {"cuda": "CUDA", "cpu": "OpenMP"}[info["backend"]]
            or a["time_integrator"] != "verlet"
        ):
            raise ValueError(f"Incorrect mesh, backend or clock for {path}")
        with np.load(info["mesh_file"], allow_pickle=False) as mesh:
            for name in ("tet", "tri", "tet_group", "tri_group"):
                np.testing.assert_array_equal(dg[name][:], mesh[name])
            xyz = mesh["vertices"] + np.array([case.shift * case.spacing, 0, 0])
            np.testing.assert_allclose(dg["vertices"][:], xyz, atol=1e-14, rtol=0)
            lo, hi = case.bounds()
            np.testing.assert_allclose([xyz.min(0), xyz.max(0)], [lo, hi], atol=1e-14, rtol=0)


def load(folder):
    """Reopen the receiver and NTFF records. Do not rely on status or the precomputed metrics."""
    manifest = json.loads((folder / "manifest.json").read_text())
    if (
        manifest["status"] != "complete"
        or set(manifest["completed"]) != set(manifest["jobs"])
        or manifest["failed"]
    ):
        raise ValueError(f"Missing finite cases in {folder}")
    records = manifest["completed"]
    arrays = {}
    for key, info in records.items():
        case, method = Case(**info["case"]), info["method"]
        path = folder / key
        ref = records[label(case) + "-none"] if method in ("three-row", "spatial-only") else None
        if inspect(path, manifest["jobs"][key], ref) != info:
            raise ValueError(f"Record mismatch in {path}")
        verify_mesh(path, case, info)
        with np.load(path / "fields.npz") as raw:
            fields = dict(raw)
        independent = read_result(
            case, path / "run.h5", fields["directions"], np.load(path / "incident.npy"), method
        )
        for name, values in independent.items():
            np.testing.assert_allclose(fields[name], values, rtol=1e-12, atol=1e-24)
        np.testing.assert_allclose(fields["axes"] @ fields["axes"].T, np.eye(2), atol=1e-13)
        electric = fields["axes"][1]
        incident = fields["incident"]
        residual = incident - np.outer(incident @ electric, electric)
        if np.max(np.linalg.norm(residual, axis=1) / np.linalg.norm(incident, axis=1)) > 1e-10:
            raise ArithmeticError(f"Wrong incident polarization in {path}")
        cosines = fields["directions"][: 2 * len(ANGLE)] @ fields["axes"][0]
        np.testing.assert_allclose(cosines, np.tile(np.cos(np.deg2rad(ANGLE)), 2), atol=1e-13)
        if not np.all(fields["valid"]) or len(fields["weights"]) != 2 * case.quadrature**2:
            raise ArithmeticError("Incomplete angular coverage or invalid RCS")
        arrays[key] = fields
    return records, arrays


def compare_backends(first, second, *, exclude=()):
    """Compare complex fields before calculating ratios or subtracting the reference."""
    first_records, cpu = first
    second_records, cuda = second
    rows = []
    for key, info in first_records.items():
        if any(key.endswith("-" + suffix) for suffix in exclude):
            continue
        other = second_records[key]
        if info["backend"] != "cpu" or other["backend"] != "cuda":
            raise ValueError("Expected a CPU run and its CUDA replica")
        for field in ("case", "method", "mesh", "mesh_file_sha256", "dt", "n", "steps"):
            if info.get(field) != other.get(field):
                raise ValueError(f"Different {field} in {key}")
        row = dict(run=key, method=info["method"])
        for field in ("probes", "incident", "far"):
            a, b = cpu[key][field], cuda[key][field]
            # Uniform Yee scattering can be at roundoff. Normalize that error
            # by the incident field and one host spacing instead of zero.
            norm = np.linalg.norm(a)
            if field == "far" and info["method"] == "yee":
                norm = np.linalg.norm(cpu[key]["incident"]) * Case(**info["case"]).spacing
            error = np.linalg.norm(a - b) / norm
            if not np.isfinite(error) or error >= 1e-9:
                raise ArithmeticError(f"{key} {field} discrepancy {error}")
            row[field + "_error"] = error
        rows.append(row)
    return pd.DataFrame(rows)


def table_of_runs(records):
    names = (
        "method",
        "backend",
        "mesh_file_sha256",
        "frozen_mesh",
        "pilot",
        "accepted",
        "base_mesh",
        "base_tets",
        "tets",
        "n",
        "min_edge_m",
        "steps",
        "dt",
        "fine_dt",
        "corrected_e",
        "corrected_h",
        "setup_s",
        "loop_s",
        "solve_s",
        "wall_s",
        "peak_rss_kib",
        "device_used_bytes",
    )
    return pd.DataFrame(
        [
            dict(
                run=key,
                **data["case"],
                mesh_hash=data.get("mesh"),
                **{k: data.get(k) for k in names},
                hdf5_sha256=data["sha256"]["run.h5"],
                fields_sha256=data["sha256"]["fields.npz"],
                weakest_incident_dB=10
                * np.log10(min(data["incident_power"]) / max(data["incident_power"])),
            )
            for key, data in records.items()
        ]
    )


def ref_key(case):
    return label(replace(case, half=8 if case.stock else 5, shift=0, mesh="standard")) + "-yee"


def integrate(data, correction=None):
    # The reported bistatic quantity already includes 4 pi. The integral
    # divided by 4 pi gives cross section integrated over all directions.
    count = 2 * len(ANGLE)
    far = data["far"]
    if correction is not None:
        for key in (
            "freq",
            "dt",
            "steps",
            "axes",
            "incident",
            "positions",
            "directions",
            "weights",
        ):
            np.testing.assert_allclose(data[key], correction[key], atol=1e-24, rtol=1e-11)
        far = far - correction["far"]
    value = (np.sum(abs(far[:, count:]) ** 2, axis=2) @ data["weights"]) / data["incident_power"]
    if correction is None:
        np.testing.assert_allclose(
            value, data["rcs"][:, count:] @ data["weights"] / (4 * np.pi), rtol=1e-11, atol=0
        )
    return value


def probe_difference(data, uniform):
    """Co-polar complex projection at the same staggered locations in the reference run."""
    incoming = uniform["probes"]
    diff = data["probes"] - incoming
    power = np.sum(abs(incoming) ** 2, axis=-1)
    if np.min(power) <= np.max(power) * 1e-4:
        raise ArithmeticError("Numerically weak uniform-Yee probe")
    co = (incoming.conj() * diff).sum(axis=-1) / power
    full = np.sum(abs(diff) ** 2, axis=-1)
    per_face = np.sqrt(full.reshape(-1, 6, 25).sum(axis=-1) / power.reshape(-1, 6, 25).sum(axis=-1))
    norm = np.sqrt(full.sum(axis=-1) / power.sum(axis=-1))
    return co.reshape(-1, 6, 5, 5), per_face, norm


def empty_table(records, arrays):
    entries, maps = [], {}
    for key, info in records.items():
        c = Case(**info["case"])
        if info["method"] != "three-row" or c.target == "pec":
            continue
        uniform = arrays[ref_key(c)]
        floor = integrate(uniform)
        values = [
            dict(**info["case"], cpw=cpw, frequency_hz=f, run=label(c), floor_m2=bg)
            for f, cpw, bg in zip(c.freq, 299792458 / (c.spacing * c.freq), floor)
        ]
        for method, short in zip(METHODS, ("Whitney", "matched")):
            name = label(c) + "-" + method
            fields = arrays[name]
            sigma = integrate(fields)
            signal = integrate(fields, uniform)
            np.testing.assert_allclose(records[name]["total_m2"], sigma, rtol=1e-12, atol=0)
            co, face, total = probe_difference(fields, uniform)
            maps[name] = co
            for q, row in enumerate(values):
                row.update(
                    {
                        short + "_raw_m2": sigma[q],
                        short + "_m2": signal[q],
                        short + "_probe_rms": total[q],
                        **{short + "_rms_" + side: face[q, i] for i, side in enumerate(FACES)},
                    }
                )
        entries += values
    df = pd.DataFrame(entries)
    df["gain_dB"] = 10 * np.log10(df.Whitney_m2 / df.matched_m2)
    df["probe_gain_dB"] = 20 * np.log10(df.Whitney_probe_rms / df.matched_probe_rms)
    return df, maps


def sphere_table(records, arrays):
    rows, patterns = [], {}
    for key, info in records.items():
        c = Case(**info["case"])
        if info["method"] != "three-row" or c.target != "pec":
            continue
        entries = [
            dict(**info["case"], frequency_hz=f, cpw=cpw, run=label(c), cut=cut)
            for f, cpw in zip(c.freq, 299792458 / (c.spacing * c.freq))
            for cut in (*CUTS, "both")
        ]
        for method, short in zip(METHODS, ("Whitney", "matched")):
            name = label(c) + "-" + method
            data = arrays[name]
            ghost = arrays[label(replace(c, target="ghost")) + "-" + method]
            np.testing.assert_allclose(ghost["incident"], data["incident"], atol=1e-25, rtol=1e-12)
            ref = data["mie"]
            cuts = data["rcs"][:, : 2 * len(ANGLE)].reshape(ref.shape)
            np.testing.assert_allclose(rms_error(cuts, ref), records[name]["rms"], atol=1e-14)
            difference = data["far"] - ghost["far"]
            residual = (
                4 * np.pi * np.sum(abs(difference) ** 2, axis=2) / data["incident_power"][:, None]
            )
            subtracted = residual[:, : 2 * len(ANGLE)].reshape(ref.shape)
            patterns[name] = cuts
            patterns[label(c) + "-mie"] = ref
            patterns[name + "-complex"] = data["far"][:, : 2 * len(ANGLE)]
            leakage = integrate(ghost)
            for k, f in enumerate(c.freq):
                for j in range(3):
                    index = (k, j) if j < 2 else k
                    truth = ref[index].ravel()
                    row = entries[3 * k + j]
                    row[short + "_rms"] = rms_error(cuts[index].ravel(), truth)
                    row[short + "_empty_subtracted_rms"] = rms_error(
                        subtracted[index].ravel(), truth
                    )
                    row[short + "_ghost_m2"] = leakage[k]
                    row[short + "_incident_power"] = data["incident_power"][k]
        rows += entries
    d = pd.DataFrame(rows)
    d["change_pp"] = 100 * (d.matched_rms - d.Whitney_rms)
    return d, patterns


def band_errors(frame):
    """Match the stock benchmark's equal-frequency RMS of the two-cut relative errors."""
    from testing.dgtd.pec_sphere.sampling import rms

    rows = []
    for key, group in frame[frame.cut == "both"].groupby("run"):
        if group.frequency_hz.nunique() != len(group):
            raise ValueError(f"Repeated frequency in {key}")
        row = dict(run=key, frequencies=len(group))
        for method in ("Whitney", "matched"):
            values = group[method + "_rms"].to_numpy()
            row[method + "_band_rms"] = rms(values)
            row[method + "_mean"] = np.mean(values)
            row[method + "_subtracted_band_rms"] = rms(group[method + "_empty_subtracted_rms"])
        rows.append(row)
    return pd.DataFrame(rows)


def stock_check(folder, records, fields):
    """Cross-check all principal cuts against the ordinary benchmark CLI."""
    from testing.dgtd.pec_sphere.sampling import read_fields, read_rcs, relative_error, rms

    rows = []
    for method in METHODS:
        for target in ("pec", "ghost"):
            case = Case(target=target, band="stock", half=8, pml=6)
            key = label(case) + "-" + method
            expected, reference = records[key], fields[key]
            suffix = "_empty" if target == "ghost" else ""
            file = folder / method / ("dgtd_subgrid_p2" + suffix + ".h5")
            with h5py.File(file) as h:
                a = h["dgtd"].attrs
                if (
                    a["interface_matching"] != method
                    or a["mesh_sha256"] != expected["mesh"]
                    or a["dt"] != expected["fine_dt"]
                    or a["host_dt"] != expected["dt"]
                    or h.attrs["Iterations"] != expected["steps"]
                ):
                    raise ValueError(f"Different CLI setup {key}")
                complex_field = read_fields(h)
                rcs = read_rcs(h)
            cut = reference["far"][:, : 2 * len(ANGLE)].reshape(complex_field.shape)
            difference = np.linalg.norm(complex_field - cut) / np.linalg.norm(cut)
            if not difference < 1e-10:
                raise ArithmeticError(f"Different complex far fields {file} {difference}")
            np.testing.assert_allclose(
                rcs,
                reference["rcs"][:, : 2 * len(ANGLE)].reshape(rcs.shape),
                rtol=1e-10,
                atol=1e-20,
            )
            rows.append(
                dict(
                    run=key,
                    mesh=expected["mesh"],
                    n=expected["n"],
                    relative_L2=difference,
                    band_rms=rms(relative_error(rcs, reference["mie"]))
                    if target == "pec"
                    else None,
                )
            )
    return pd.DataFrame(rows)


def local_probe(root):
    """Recompute the original single-probe residual, including the half-step reference."""
    from scipy.constants import c
    from testing.dgtd.pec_sphere.sampling import FREQ

    rows = []
    for factor in (0.5, 1.0):
        for angle in (0, 45):
            baseline = None
            for profile in METHODS:
                folder = root / f"{factor}-{profile}"
                signals = []
                for suffix in ("yee", "dgtd_subgrid"):
                    with h5py.File(folder / f"probe_{angle}_{suffix}.h5") as h:
                        steps, dt = int(h.attrs["Iterations"]), float(h.attrs["dt"])
                        np.testing.assert_allclose(
                            dt, factor * 0.0025 / (c * np.sqrt(3)), rtol=1e-8, atol=0
                        )
                        trace = next(iter(h["rxs"].values()))["Ez"][:]
                        if len(trace) != steps or not np.isfinite(trace).all():
                            raise ValueError("Invalid field in the incident-side receiver")
                        signals.append(
                            np.exp(-2j * np.pi * FREQ[:, None] * dt * np.arange(steps)) @ trace
                        )
                        if suffix == "yee":
                            clock = steps, dt
                        else:
                            attrs = h["dgtd"].attrs
                            if attrs["interface_matching"] != profile or (steps, dt) != clock:
                                raise ValueError(
                                    "Different profile or time grid in the probe check"
                                )
                            pair = (
                                attrs["mesh_sha256"],
                                2 * attrs["substeps_per_half_step"],
                                steps,
                                dt,
                            )
                if baseline is None:
                    baseline = pair, signals[0]
                if pair != baseline[0] or not np.array_equal(signals[0], baseline[1]):
                    raise ValueError("Different meshes, clocks or reference fields")
                ratio = abs(signals[0]) / abs(signals[0]).max()
                if not (ratio > 0.01).all():
                    raise ValueError("Incident spectrum drops below the -40 dB threshold")
                values = (signals[1] - signals[0]) / signals[0]
                report = pd.read_csv(folder / "reflection.csv")
                part = report[report.azimuth_deg == angle]
                measured = part.relative_amplitude * np.exp(1j * np.deg2rad(part.phase_deg))
                np.testing.assert_allclose(values, measured, rtol=1e-10, atol=1e-14)
                np.testing.assert_allclose(FREQ, part.frequency_GHz * 1e9)
                for freq, value, power in zip(FREQ, values, ratio):
                    rows.append(
                        dict(
                            host_courant=factor,
                            azimuth_deg=angle,
                            profile=profile,
                            frequency_hz=freq,
                            mesh=pair[0],
                            n=pair[1],
                            steps=steps,
                            dt=dt,
                            incident_dB=20 * np.log10(power),
                            residual_re=value.real,
                            residual_im=value.imag,
                            amplitude=abs(value),
                        )
                    )
    return pd.DataFrame(rows)


def sensitivity(first, longer):
    """Vary one acquisition setting at a time on exactly the same geometry."""
    records, fields = (dict(a, **b) for a, b in zip(first, longer))
    if len(records) != len(first[0]) + len(longer[0]):
        raise ValueError("Duplicated record for a convergence check")
    stock = Case(target="pec", band="stock", half=8, pml=6)
    tests = [(stock, "record", 2)]
    for direction in ("axial", "face"):
        case = Case(target="pec", direction=direction)
        tests.extend(
            [
                (case, "record", 2),
                (replace(case, record=2), "record", 4),
                (case, "pml", 12),
                (replace(case, record=4), "pml", 12),
                (case, "quadrature", 18),
            ]
        )
    rows = []
    for case, factor, value in tests:
        changed = replace(case, **{factor: value})
        for method in METHODS:
            keys = [label(c) + "-" + method for c in (case, changed)]
            a, b = [records[k] for k in keys]
            for name in ("mesh", "mesh_file_sha256", "n", "dt", "fine_dt", "frequencies_hz"):
                if a[name] != b[name]:
                    raise ValueError(f"Different {name} in {keys}")
            if factor != "record" and a["steps"] != b["steps"]:
                raise ValueError("Changed observation time")
            if factor == "record" and b["steps"] < 2 * a["steps"] - 2:
                raise ValueError("Record did not double")
            x, y = [fields[k] for k in keys]
            for name in ("freq", "positions", "axes", "mie"):
                np.testing.assert_array_equal(x[name], y[name])
            sigma = [integrate(measurement) for measurement in (x, y)]
            truth = x["mie"].reshape(len(case.freq), -1)
            patterns = [d["rcs"][:, : truth.shape[1]] for d in (x, y)]
            errors = [rms_error(cuts, truth) for cuts in patterns]
            difference = np.linalg.norm(patterns[0] - patterns[1], axis=1)
            difference /= np.linalg.norm(truth, axis=1)
            for i, f in enumerate(case.freq):
                rows.append(
                    dict(
                        band=case.band,
                        direction=case.direction,
                        frequency_hz=f,
                        method=method,
                        factor=factor,
                        before=keys[0],
                        after=keys[1],
                        record=case.record,
                        initial=getattr(case, factor),
                        final=value,
                        initial_rms=errors[0][i],
                        final_rms=errors[1][i],
                        change_pp=100 * (errors[1][i] - errors[0][i]),
                        pattern_change=difference[i],
                        integrated_change=sigma[1][i] / sigma[0][i] - 1,
                    )
                )
    result = pd.DataFrame(rows)
    if not np.isfinite(result.select_dtypes("number")).all().all():
        raise ArithmeticError("Nonfinite convergence measurements")
    return result


def plot_maps(maps, dest):
    case = Case(half=5, direction="face", psi=90)
    signals = [100 * maps[label(case) + "-" + m][2] for m in METHODS]
    images = [part for x in signals for part in (x.real, x.imag)]
    span = max(abs(x[[0, 1, 5]]).max() for x in images)
    fig, axs = plt.subplots(4, 3, figsize=(8.4, 8.5), sharex=True, sharey=True)
    heading(
        fig,
        "Empty box residuals on the Yee grid",
        "Face diagonal, 6 cells per wavelength, 10-cell box. Each map uses the uniform-field phase.",
        0.08,
    )
    fig.subplots_adjust(top=0.81, left=0.19, bottom=0.12, right=0.85, wspace=0.10, hspace=0.17)
    for i, row in enumerate(images):
        for j, side in enumerate((0, 1, 5)):
            ax = axs[i, j]
            ax.grid(False)
            color = ax.imshow(
                row[side].T,
                origin="lower",
                extent=(-5, 5, -5, 5),
                cmap="RdBu_r",
                norm=TwoSlopeNorm(0, -span, span),
                interpolation="nearest",
            )
            ax.set_xticks([-4, 0, 4])
            ax.set_yticks([-4, 0, 4])
            ax.set_box_aspect(1)
            if i == 0:
                ax.set_title(
                    ["Incident  ·  x−", "Transmitted  ·  x+", "Lateral  ·  z+"][j], fontsize=10
                )
            if i == 3:
                ax.set_xlabel(["y   (cells)", "y   (cells)", "x   (cells)"][j])
            if j == 0:
                ax.set_ylabel(
                    ("Whitney" if i < 2 else "Three rows")
                    + "\n"
                    + ("Real" if i % 2 == 0 else "Imaginary"),
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=16,
                )
    cb = fig.colorbar(color, cax=fig.add_axes([0.871, 0.225, 0.021, 0.46]))
    cb.set_label("Projected residual (% of incident amplitude)", labelpad=9)
    fig.text(
        0.08,
        0.035,
        "Vertical offsets use z on the x planes and y on the z plane. The probe spacing is two Yee cells.",
        size=8,
        color=MUTED,
    )
    save(fig, dest, "residuals")


def plot_boxes(df, dest):
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.8), sharex=True, sharey=True)
    from matplotlib.ticker import ScalarFormatter

    extent = df[["Whitney_m2", "matched_m2"]].to_numpy() * 1e6
    heading(
        fig,
        "Scattering by an empty DG box",
        "Lines show medians over two polarizations and two positions. Bands span all four runs on each mesh.",
    )
    fig.subplots_adjust(top=0.79, bottom=0.16, left=0.09, right=0.97, wspace=0.09, hspace=0.16)
    for i, half in enumerate([3, 5]):
        for j, direction in enumerate(DIR):
            ax = axs[i, j]
            cases = df[(df.mesh == "standard") & (df.half == half) & (df.direction == direction)]
            assert len(cases) == 12
            for col, method, marker in (
                ("Whitney_m2", "none", "o"),
                ("matched_m2", "three-row", "s"),
            ):
                grp = cases.groupby("frequency_hz")[col].agg(["min", "median", "max"])
                f = grp.index.to_numpy() / 1e9
                ax.fill_between(
                    f, grp["min"] * 1e6, grp["max"] * 1e6, color=COLORS[method], alpha=0.15
                )
                ax.plot(
                    f,
                    grp["median"] * 1e6,
                    marker=marker,
                    color=COLORS[method],
                    label=LABELS[method],
                )
            ax.set_xticks([6, 7.5, 10])
            ax.set_xlim(5.65, 10.35)
            ax.set_yscale("log")
            ax.set_yticks([1, 3, 10, 30, 100, 300])
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.set_ylim(0.8 * extent.min(), 1.25 * extent.max())
            if i == 0:
                ax.set_title(DIR[direction])
            if j == 0:
                ax.set_ylabel(f"{2 * half}-cell box\nCross section (mm²)")
    fig.text(0.52, 0.092, "Frequency (GHz)", ha="center")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.52, 0.012))
    save(fig, dest, "empty_box")


def plot_sphere(frame, patterns, dest):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.79, bottom=0.14, hspace=0.48, wspace=0.24)
    heading(
        fig,
        "PEC sphere error depends on illumination",
        "Top row shows angular RMS over both principal cuts in linear cross section. The lower row shows a single perpendicular cut.",
    )
    for j, c in enumerate(
        [
            Case(target="pec", band="stock", half=8, pml=6),
            Case(target="pec"),
            Case(target="pec", direction="face"),
        ]
    ):
        ax = axes[0, j]
        ax.set_title(["Stock   ·   axial", "Coarse   ·   axial", "Coarse   ·   face diagonal"][j])
        d = frame[(frame.run == label(c)) & (frame.cut == "both")]
        assert len(d) == len(c.freq)
        for method, key, marker in zip(METHODS, ("Whitney", "matched"), ("o", "s")):
            ax.plot(
                c.freq / 1e9,
                d[key + "_rms"] * 100,
                color=COLORS[method],
                label=LABELS[method],
                marker=marker,
            )
        if j == 0:
            ax.set_ylabel("Relative RMS error (%)")
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Frequency (GHz)")
        ax.set_xticks([2, 3, 4, 5] if c.stock else [6, 7.5, 10])
        ax = axes[1, j]
        for method in ("mie", *METHODS):
            pattern = patterns[label(c) + "-" + method][-1, 0, :]
            style = (
                dict(color=ORANGE, label="Mie", ls="--", lw=1.9)
                if method == "mie"
                else dict(color=COLORS[method], label=LABELS[method])
            )
            ax.plot(ANGLE, pattern * 1e6, **style)
        ax.set_title(f"{c.freq[-1] / 1e9:.2f} GHz", fontsize=10)
        ax.set_xlim(0, 180)
        ax.set_xticks(range(0, 181, 45))
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Scattering angle (degrees)")
        if j == 0:
            ax.set_ylabel("Bistatic RCS (mm²)")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.52, 0.008))
    save(fig, dest, "sphere")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--batches", nargs="+", default=["boxes", "spheres"])
    parser.add_argument("--replica", help="Independent CUDA copy of the CPU sphere cases")
    parser.add_argument("--stock-cli", help="Directory with the original sphere CLI outputs")
    parser.add_argument(
        "--local-probe", help="Output of both profiles and clocks of coupling_accuracy"
    )
    args = parser.parse_args()
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    if args.local_probe:
        local_probe(args.root / args.local_probe).to_csv(dest / "local_probe.csv", index=False)
    convergence = {}
    for group in args.batches:
        records, fields = load(args.root / group)
        if group in ("spheres", "longer"):
            convergence[group] = (records, fields)
        table_of_runs(records).to_csv(dest / f"{group}_runs.csv", index=False)
        leakage, maps = empty_table(records, fields)
        leakage.to_csv(dest / f"{group}_leakage.csv", index=False)
        np.savez_compressed(dest / f"{group}_probes.npz", **maps)
        print(group, len(records), "runs", len(leakage), "empty comparisons", flush=True)
        if group == "boxes":
            plot_boxes(leakage, dest)
            plot_maps(maps, dest)
        else:
            frame, patterns = sphere_table(records, fields)
            frame.to_csv(dest / f"{group}_error.csv", index=False)
            band_errors(frame).to_csv(dest / f"{group}_band.csv", index=False)
            np.savez_compressed(dest / f"{group}_patterns.npz", **patterns)
            if group == "spheres":
                plot_sphere(frame, patterns, dest)
                if args.stock_cli:
                    stock_check(args.root / args.stock_cli, records, fields).to_csv(
                        dest / "stock_cli.csv", index=False
                    )
    if args.replica:
        replica = load(args.root / args.replica)
        if replica[0].keys() != convergence["spheres"][0].keys():
            raise ValueError("Incomplete sphere replica")
        compare_backends(convergence["spheres"], replica).to_csv(
            dest / "sphere_backends.csv", index=False
        )
        table_of_runs(replica[0]).to_csv(dest / "sphere_gpu_runs.csv", index=False)
        convergence["spheres"] = replica
    if len(convergence) == 2:
        checks = sensitivity(convergence["spheres"], convergence["longer"])
        checks.to_csv(dest / "sphere_convergence.csv", index=False)
        print(checks.groupby(["factor", "record"]).change_pp.agg(["count", "min", "max"]))


if __name__ == "__main__":
    main()
