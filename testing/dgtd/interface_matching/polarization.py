"""Test the planar comparison for arbitrary coherent mixtures of the two incident modes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from .charts import BRICK, INK, MUTED, TEAL, heading, plt, save
from .modal import Wave
from .planar_report import PLANAR, table
from .sweep import digest


def adj(a):
    return a.conj().swapaxes(-2, -1)


def hermitian(a):
    return 0.5 * (a + adj(a))


def extreme(first, second, *, linear=False):
    """Minimize the power ratio for the same incident state in both runs."""
    x, y = adj(first) @ first, adj(second) @ second
    if linear:
        x, y = x.real, y.real
    eigen, vectors = eigh(x, y)
    a = vectors[:, 0]
    a /= np.linalg.norm(a)
    # Set the larger component real to fix the irrelevant common phase.
    pivot = a[abs(a).argmax()]
    a = a * (pivot.conjugate() / abs(pivot))
    before, after = (np.linalg.norm(op @ a) ** 2 for op in (first, second))
    np.testing.assert_allclose(before / after, eigen[0], rtol=1e-9, atol=0)
    if not linear:
        # For an unrestricted Jones vector u = first @ a, maximize
        # ||second @ inv(first) @ u|| at fixed ||u||.
        sigma = np.linalg.norm(np.linalg.solve(first.T, second.T).T, 2)
        np.testing.assert_allclose(before / after, 1 / sigma**2, rtol=1e-9, atol=0)
    return a, 10 * np.log10(before), 10 * np.log10(after)


def operators(wave, reflection, spectrum, load):
    """Input admittance and power forms for superposed *power-normalized* inputs."""
    root = np.diag(np.sqrt(wave.target))
    eye = np.eye(2)
    y = root @ (eye - reflection) @ np.linalg.inv(eye + reflection) @ root
    normalized = np.linalg.inv(root) @ y @ np.linalg.inv(root)
    np.testing.assert_allclose(
        np.linalg.solve(eye + normalized, eye - normalized), reflection, atol=2e-14, rtol=0
    )
    e = spectrum @ np.linalg.inv(root)
    coef = np.cos(wave.poles(len(load))[2].real / 2) / np.cos(wave.w * wave.t / 2)
    transmitted = coef[:, None, None] * hermitian(adj(e) @ load @ e)
    reflected = adj(reflection) @ reflection
    error = np.linalg.norm(eye - reflected - transmitted.sum(axis=0), 2)
    floor = np.linalg.eigvalsh(transmitted).min()
    if not (error < 1e-5 and floor >= -2e-7 and np.linalg.eigvalsh(hermitian(y)).min() >= -1e-8):
        raise ArithmeticError("Invalid modal power or admittance on a mixed input")
    return y, transmitted, error, floor


def matrices(m):
    return {
        f"Y_{row}_{col}_{component}": value(m[i, j])
        for i, row in enumerate(("TM", "TE"))
        for j, col in enumerate(("TM", "TE"))
        for component, value in (("re", np.real), ("im", np.imag))
    }


def reflection(columns):
    co = columns.co_re.to_numpy() + 1j * columns.co_im.to_numpy()
    cross = columns.cross_re.to_numpy() + 1j * columns.cross_im.to_numpy()
    if list(columns.pol) != ["TM", "TE"]:
        raise ValueError("Expected the TM and TE inputs in column order")
    return np.array([[co[0], cross[1]], [cross[0], co[1]]])


def archives(root, groups, *, mesh=False):
    """Index exact raw files by case and mesh. Support recorded restarts."""
    found = {}
    for group in groups:
        folder = root / group
        record = json.loads((folder / "manifest.json").read_text())
        for name, info in record["completed"].items():
            key = (name, int(record["jobs"][name]["fine_cubes_per_host"])) if mesh else name
            if mesh and (name.startswith("S") or int(name[1:]) > 224):
                continue
            file = folder / f"{name}.npz"
            if key in found or info["raw_sha256"] != digest(file):
                raise ValueError(f"Repeated or modified {file}")
            found[key] = file
    return found


def paired(fields, method):
    x, y = fields["Whitney"], fields[method]
    output = {}
    for name, real in (("linear", True), ("general", False)):
        a, first, second = extreme(x, y, linear=real)
        output.update(
            {
                f"{name}_gain_dB": first - second,
                f"{name}_Whitney_dB": first,
                f"{name}_matched_dB": second,
                f"{name}_TM_re": a[0].real,
                f"{name}_TM_im": a[0].imag,
                f"{name}_TE_re": a[1].real,
                f"{name}_TE_im": a[1].imag,
            }
        )
    output["weakest_axis_dB"] = (
        20 * np.log10(np.linalg.norm(x, axis=0) / np.linalg.norm(y, axis=0))
    ).min()
    output["peak_gain_dB"] = 20 * np.log10(np.linalg.norm(x, 2) / np.linalg.norm(y, 2))
    return output


def study(data, inputs, *, independent=None):
    forms, combos = [], []
    for (case, r), frame in data.groupby(["case_id", "fine_cubes_per_host"]):
        meta = frame.iloc[0].to_dict()
        wave = Wave(meta)
        key = case if independent else (case, r)
        details = {
            k: meta[k]
            for k in (
                "case_id",
                "series",
                "dg_order",
                "host_cpw",
                "theta_deg",
                "phi_deg",
                "host_courant_factor",
                "fine_cubes_per_host",
                "fundamental_propagates",
            )
        }
        fields = {}
        with np.load(inputs[key], allow_pickle=False) as raw:
            for model, columns in frame.groupby("model"):
                columns = columns.sort_values("pol", ascending=False)
                mat = fields[model] = reflection(columns)
                prefix = f"half-space_{model}_"
                np.testing.assert_allclose(mat, raw[prefix + "R"], rtol=0, atol=1e-15)
                minimum = np.linalg.svd(mat, compute_uv=False)[-1]
                if minimum < 100 * np.linalg.norm(raw["uniform"]):
                    raise ArithmeticError("Reflected mode too close to the measured noise floor")
                n = int(columns.n.iloc[0])
                y, power, error, floor = operators(
                    wave, mat, raw[prefix + "spectrum"], raw[f"G_{n}"]
                )
                np.testing.assert_allclose(
                    power.diagonal(axis1=1, axis2=2), raw[prefix + "power"], atol=1e-13, rtol=0
                )
                forms.append(
                    dict(
                        **details,
                        model=model,
                        n=n,
                        **matrices(y),
                        Y_TM_target=wave.target[0],
                        Y_TE_target=wave.target[1],
                        min_bin_eigenvalue=floor,
                        balance_norm=error,
                        min_singular=minimum,
                        max_singular=np.linalg.norm(mat, 2),
                        cross_fraction_TM=abs(mat[1, 0]) ** 2 / np.linalg.norm(mat[:, 0]) ** 2,
                        cross_fraction_TE=abs(mat[0, 1]) ** 2 / np.linalg.norm(mat[:, 1]) ** 2,
                    )
                )
        method = "Clock rule" if "Clock rule" in fields else "Combined"
        result = paired(fields, method)
        if independent:
            with np.load(independent[key], allow_pickle=False) as measured:
                check = paired(
                    {name: measured[name + "_R"] for name in ("Whitney", method)}, method
                )
            for tag in ("linear", "general"):
                error = abs(result[tag + "_gain_dB"] - check[tag + "_gain_dB"])
                if error > 1e-5:
                    raise ArithmeticError(f"Independent mixed polarization mismatch {case}")
                result[tag + "_gain_error_dB"] = error
        combos.append(dict(**details, model=method, **result))
    matrices_table, pairs = pd.DataFrame(forms), pd.DataFrame(combos)
    for frame in (matrices_table, pairs):
        if not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ArithmeticError("Nonfinite polarization measurement")
    if len(forms) != len(data) // 2 or len(pairs) != len(inputs):
        raise ValueError("Incomplete polarization study")
    return matrices_table, pairs


def illustrate(frame, pairs, dest):
    """Show the sensitivity to phase at the most adverse held-out mixture."""
    selected = pairs[pairs.series == "holdout"]
    point = selected.loc[selected.general_gain_dB.idxmin()]
    a = complex(point.general_TM_re, point.general_TM_im)
    b = complex(point.general_TE_re, point.general_TE_im)
    phi = np.angle(b / a, deg=True)
    angle = np.rad2deg(np.arctan2(abs(b), abs(a)))
    data = frame[frame.case_id == point.case_id]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.95))
    heading(
        fig,
        f"{point.case_id}  ·  Changing the phase between the incident modes",
        f"{point.host_cpw:g} cells per wavelength at {point.theta_deg:g}° incidence and {point.phi_deg:g}° azimuth. "
        "Both panels use the same incident power.",
    )
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.23, top=0.73, wspace=0.26)
    angles = np.linspace(0, 36, 361)
    phases = np.linspace(-180, 180, 721)

    def inputs(deg, phase):
        return np.stack(
            [np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg)) * np.exp(1j * np.deg2rad(phase))]
        )

    for ax, x, state, loc, name, label, ticks in (
        (
            axes[0],
            phases,
            inputs(angle * np.ones_like(phases), phases),
            phi,
            f"TE carries {100 * abs(b) ** 2:.2f}% of the incident power",
            "TE phase relative to TM (degrees)",
            [-180, -90, 0, 90, 180],
        ),
        (
            axes[1],
            angles,
            inputs(angles, phi),
            angle,
            f"TE phase fixed at {phi:.1f}°",
            "Mixing angle from TM (degrees)",
            [0, 6, 12, 18, 24, 30, 36],
        ),
    ):
        ax.set_title(name, loc="left")
        ax.axvline(loc, color=MUTED, lw=1, ls=":")
        for method, color, label_text in (
            ("Whitney", INK, "Whitney"),
            (point.model, TEAL, "Three rows"),
        ):
            op = reflection(data[data.model == method].sort_values("pol", ascending=False))
            values = 20 * np.log10(np.linalg.norm(op @ state, axis=0))
            ax.plot(x, values, label=label_text, color=color)
            ax.scatter(
                [loc], [20 * np.log10(np.linalg.norm(op @ [a, b]))], color=color, s=22, zorder=5
            )
        ax.set_xticks(ticks)
        ax.set_xlim(x.min(), x.max())
        ax.set_ylabel("Total reflected power (dB)")
        ax.set_xlabel(label)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.08, 0.037), ncol=2
    )
    fig.text(
        0.5,
        0.065,
        f"The dots mark the largest loss at a common input ({-point.general_gain_dB:.3f} dB).",
        color=BRICK,
    )
    save(fig, dest, "polarization")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--double", nargs="+", default=["double-pilot", "double-all"])
    parser.add_argument("--refinement", action="store_true")
    parser.add_argument("--r5", nargs="+", default=["r5-plan"])
    parser.add_argument("--r6", nargs="+", default=["r6-plan"])
    args = parser.parse_args()
    dest = args.dest
    data = table(dest / "planar.csv.gz")
    primary = data[data.calculation == "half-space"]
    independent = archives(args.root, args.double)
    inputs = archives(args.root, PLANAR)
    if len(independent) != 250 or inputs.keys() != independent.keys():
        raise ValueError("Need every independent polarization pair")
    matrices_table, pairs = study(primary, inputs, independent=independent)
    illustrate(primary, pairs, dest)
    print(
        pairs.groupby(["series", "fundamental_propagates"])[
            ["general_gain_dB", "linear_gain_dB", "weakest_axis_dB", "peak_gain_dB"]
        ].min()
    )
    print("Worst power balance over Jones vectors", matrices_table.balance_norm.max())
    print("Maximum independent discrepancy", pairs.general_gain_error_dB.max())
    compression = {"method": "gzip", "mtime": 0}
    matrices_table.to_csv(dest / "admittance.csv.gz", index=False, compression=compression)
    pairs.to_csv(dest / "polarization.csv", index=False)
    if args.refinement:
        groups = ["resolution", "loss-r5", "margin-r5", *args.r5, *args.r6]
        controls = table(dest / "mesh_controls.csv.gz")
        raw = archives(args.root, groups, mesh=True)
        if len(raw) != 448:
            raise ValueError("Incomplete P3 refinement")
        refined, pairs = study(controls, raw)
        refined.to_csv(dest / "admittance_mesh.csv.gz", index=False, compression=compression)
        pairs.to_csv(dest / "polarization_mesh.csv", index=False)


if __name__ == "__main__":
    main()
