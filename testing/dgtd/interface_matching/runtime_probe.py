"""Compare the first shared-edge steps of the compiled solver and the periodic strip."""

import argparse
import json
from itertools import combinations, permutations, product
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd

import gprMax as g
from gprMax import config
from gprMax.dgtd.matching import WHITNEY
from gprMax.solvers import Solver

from . import modal, transient
from .sweep import cases, digest, write_json

DX = 0.003
GROUPS = ((5, 136, 145), (219,), (220,), (221,))
COUNT = 5


def mesh(r, width):
    """One host cell deep, r fine Kuhn cubes per host edge on all three axes."""
    offsets = np.array(
        [
            np.vstack((np.zeros(3, dtype=int), np.eye(3, dtype=int)[list(order)].cumsum(0)))
            for order in permutations(range(3))
        ]
    )
    shape = np.array([1, width, width]) * r
    xyz = np.indices(shape + 1).reshape(3, -1).T
    cubes = np.indices(shape).reshape(3, -1).T
    tet = np.ravel_multi_index(
        np.moveaxis((cubes[:, None, None, :] + offsets).reshape(-1, 4, 3), -1, 0), shape + 1
    )
    facets = np.concatenate([tet[:, f] for f in combinations(range(4), 3)])
    faces, counts = np.unique(np.sort(facets, axis=1), axis=0, return_counts=True)
    outer = faces[counts == 1]
    return dict(
        vertices=(3 + xyz / r) * DX,
        tet=tet,
        tet_names=np.array(["free_space"]),
        tet_group=np.zeros(len(tet), int),
        tri=outer,
        tri_names=np.array(["yee"]),
        tri_group=np.zeros(len(outer), int),
        gmsh_version="explicit Cartesian array",
    )


def reference(wave, rows, n, alpha, count):
    h = wave.t / n
    # Only this causal prefix can affect the first count edge samples.
    kernel = np.zeros((n, 2, 2), dtype=complex)
    for m, l in product(range(wave.r), repeat=2):
        phase, sample = transient.projection(wave, m, l)
        if np.linalg.norm(sample) >= 1e-13:
            kernel[:count] += transient.impulse(
                transient.stack(wave, phase, sample), h, wave.r, count
            )
    output, trace = transient.advance_port(kernel, rows, n, h, alpha, wave.q)
    return np.vstack((output[:1], trace[1 : count + 1]))


def probe(solver, case, width, count):
    """Both channels, using the real solver twice to obtain each complex response."""
    wave = modal.Wave(case)
    grid = solver.updates.grid
    geom = grid.dgtd_geometry
    runtime = solver.dgtd
    link = geom.link
    rows = link.storage.rows if link.storage else WHITNEY
    units = 1 / (DX * np.sqrt(config.m0 * config.e0))
    z = np.sqrt(config.m0 / config.e0)
    alpha = link.filter_weight * units**2
    n = 2 * runtime.steps
    target = (
        "Whitney"
        if not link.storage
        else ("Combined" if wave.t == 1 / np.sqrt(3) else "Clock rule")
    )
    _, ideal, _, (n0, alpha0, bound0) = next(v for v in modal.variants(wave) if v[0] == target)
    if n0 != n:
        raise ValueError("Unexpected rounding change in n")
    np.testing.assert_allclose(grid.dt * units, wave.t, atol=2e-12, rtol=0)
    wave.t = grid.dt * units
    expected = reference(wave, rows, n, alpha, count)
    ii, jj, kk = link.lo + [0, width // 2, width // 2]
    # A field one Yee step outside the face produces a unit slow kick.
    # The tangential channels here are (Ey, Ez) and Z0 (Hz, -Hy).
    coords = np.indices(grid.Ex.shape)
    ky, kz = wave.ky, wave.kz
    phase = np.exp(1j * (ky * (coords[1] - jj) + kz * (coords[2] - kk)))
    plane = coords[0] == ii - 1
    offsets = np.exp(0.5j * np.array([ky, kz]))
    result = np.zeros_like(expected)
    for channel, part in product(range(2), (1, 1j)):
        runtime.state.fill(0)
        runtime.boundary_h.fill(0)
        for q, field in enumerate((grid.Ey, grid.Ez)):
            signal = (2 / wave.t) * wave.basis[q, channel] * offsets[q] * phase
            field[plane] = (signal / part).real[plane]
        runtime._outer_magnetic_half()
        for action in runtime.filter_readout:
            action()
        runtime.write_h()
        hh = z * np.array([grid.Hz[ii - 1, jj, kk], -grid.Hy[ii - 1, jj, kk]])
        result[0, :, channel] += part * (wave.basis.T @ (hh / offsets))
        for t in range(1, count + 1):
            runtime._advance(1)
            runtime.write_e()
            ee = np.array([grid.Ey[ii, jj, kk], grid.Ez[ii, jj, kk]])
            result[t, :, channel] += part * (wave.basis.T @ (ee / offsets))
    runtime.state.fill(0)
    runtime.boundary_h.fill(0)
    for field in (grid.Ex, grid.Ey, grid.Ez, grid.Hx, grid.Hy, grid.Hz):
        field.fill(0)

    info = dict(
        case_id=case["case_id"],
        profile=link.profile,
        width=width,
        tets=geom.op.k,
        mesh=geom.metadata["mesh_sha256"],
        n=n,
        T=wave.t,
        alpha=alpha,
        bound=geom.metadata["interface_bound_s2_inv"] / units**2,
        alpha_planar=alpha0,
        bound_planar=bound0,
        change_C0=rows[0, 0] - ideal[0, 0],
    )
    return info, rows, result, expected


def run(folder, profile, indices, width):
    inputs = [cases()[i - 1] for i in indices]
    case = inputs[0]
    wave = modal.Wave(case)
    cells = np.array([1, width, width])
    scene = g.Scene()
    for item in (
        g.Domain(p1=tuple((cells + 6) * DX)),
        g.Discretisation(p1=(DX,) * 3),
        g.TimeStepStabilityFactor(f=float(case["host_courant_factor"])),
        g.OMPThreads(n=1),
        g.PMLThickness(thickness=0),
        g.TimeWindow(iterations=2),
    ):
        scene.add(item)
    region = g.SubGridDGTD((3 * DX,) * 3, tuple((3 + cells) * DX), interface_matching=profile)
    region.add(g.DGTDMesh("coarser", max_frequency=8e9))
    region.add(g.DGTDSolver(field_order=wave.p, time_integrator="verlet"))
    scene.add(region)
    folder.mkdir()

    def measure(solver, iterator):
        for item in inputs:
            info, rows, actual, expected = probe(solver, item, width, COUNT)
            stem = folder / info["case_id"]
            np.savez_compressed(
                stem.with_suffix(".npz"), rows=rows, actual=actual, expected=expected
            )
            info["sha256"] = digest(stem.with_suffix(".npz"))
            write_json(stem.with_suffix(".json"), info)
            print("Probe", stem, abs(actual - expected).max((1, 2)), flush=True)

    with (
        patch("gprMax.dgtd.runtime.read_mesh", return_value=mesh(wave.r, width)),
        patch.object(Solver, "_solve", measure),
    ):
        g.run(
            scenes=[scene],
            outputfile=folder / "box",
            cpu_precision="double",
            hide_progress_bars=True,
        )


def design():
    for indices in GROUPS:
        for width in (4, 6, 8) if indices[0] in (5, 219) else (4,):
            for profile in ("none", "three-row"):
                yield f"Y{indices[0]:03}-{width}-{profile}", profile, indices, width


def read(root, dest):
    samples, checks, profiles = {}, {}, {}
    for folder, profile, indices, width in design():
        for i in indices:
            key = f"Y{i:03}"
            stem = root / folder / key
            info = json.loads(stem.with_suffix(".json").read_text())
            if (info["case_id"], info["profile"], info["width"], info["tets"]) != (
                key,
                profile,
                width,
                6 * 4**3 * width**2,
            ) or info.pop("sha256") != digest(stem.with_suffix(".npz")):
                raise ValueError(f"Unexpected probe record {stem}")
            with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
                actual, expected, rows = data["actual"], data["expected"], data["rows"]
            for array in (actual, expected):
                if array.shape != (COUNT + 1, 2, 2) or not np.isfinite(array).all():
                    raise ValueError("Invalid measured impulse")
            with h5py.File(stem.parent / "box.h5") as h:
                group = h["dgtd"]
                if (
                    group.attrs["mesh_sha256"] != info["mesh"]
                    or group.attrs["interface_matching"] != profile
                    or 2 * group.attrs["substeps_per_half_step"] != info["n"]
                ):
                    raise ValueError("Mesh, profile or clock mismatch")
                if profile != "none":
                    np.testing.assert_array_equal(group["yee_storage/rows"][:], rows)
            tag = f"{key}_{profile}_{width}"
            samples[tag + "_solver"] = actual
            samples[tag + "_strip"] = expected
            delta = abs(actual - expected).max((1, 2))
            # One extra transverse tile shields one further shared-edge update.
            if delta[: width // 2].max() > 2e-12:
                raise ArithmeticError(f"Interior update mismatch in {tag}")
            checks[tag] = dict(
                **info,
                magnetic_error=delta[0],
                **{f"electric_error_{t}": v for t, v in enumerate(delta[1:], 1)},
            )
            group = (float(cases()[i - 1]["host_courant_factor"]), profile)
            clock = (info["n"], info["alpha"], *rows.ravel())
            np.testing.assert_allclose(
                profiles.setdefault(group, clock), clock, rtol=1e-12, atol=1e-15
            )
    summary = pd.DataFrame(checks.values())
    if (summary.groupby("width").mesh.nunique() != 1).any():
        raise ValueError("Unequal meshes at a fixed width")
    summary.to_csv(dest / "runtime_probe.csv", index=False)
    np.savez_compressed(dest / "runtime_probe.npz", **samples)
    return profiles


def sensitivity(root, dest, clocks):
    """Keep the interface planar but use the global box bound and exchange cap."""
    from . import strip
    from .planar_report import PLANAR, table

    entries = []
    for batch in PLANAR:
        folder = root / batch
        manifest = json.loads((folder / "manifest.json").read_text())
        for key, case in manifest["jobs"].items():
            wave = modal.Wave(case)
            if (wave.p, wave.r) != (3, 4):
                continue
            raw = folder / f"{key}.npz"
            if digest(raw) != manifest["completed"][key]["raw_sha256"]:
                raise ValueError(f"Modified radiation maps for {key}")
            with np.load(raw, allow_pickle=False) as data:
                for profile in ("none", "three-row"):
                    n, alpha, *values = clocks[float(case["host_courant_factor"]), profile]
                    rows = np.array(values).reshape(3, 4)
                    radiation, gram = data[f"G_{n}"], data[f"L_{n}"]
                    reflection, spectrum = modal.response(wave, rows, alpha, radiation, gram)
                    power = modal.power(wave, radiation, spectrum)
                    port, trace = strip.fine_period(wave, rows, alpha, radiation, gram)
                    measured, drive, _, _ = strip.measure(wave, rows, port, trace)
                    np.testing.assert_allclose(measured, reflection, rtol=0, atol=1e-10)
                    np.testing.assert_allclose(drive, spectrum, rtol=0, atol=1e-10)
                    reflected = (abs(reflection) ** 2).sum(axis=0)
                    balance = 1 - reflected - power.sum(axis=0)
                    if not (
                        np.isfinite(power).all()
                        and power.min() > -2e-7
                        and abs(balance).max() < 1e-5
                    ):
                        raise ArithmeticError(f"Invalid power for {key}")
                    db = 10 * np.log10(reflected)
                    if profile == "none":
                        baseline, base_p = db, power[0]
                    for j, pol in enumerate(("TM", "TE")):
                        co, cross = reflection[j, j], reflection[1 - j, j]
                        entries.append(
                            dict(
                                case_id=key,
                                pol=pol,
                                profile=profile,
                                n=n,
                                alpha=alpha,
                                C0=rows[0, 0],
                                C1=rows[1, 0],
                                co_re=co.real,
                                co_im=co.imag,
                                cross_re=cross.real,
                                cross_im=cross.imag,
                                total_dB_box_cap=db[j],
                                gain_dB_box_cap=baseline[j] - db[j],
                                P0_box_cap=power[0, j],
                                P_other_box_cap=power[1:, j].sum(),
                                P0_gain_pp_box_cap=100 * (power[0, j] - base_p[j]),
                                balance_error=balance[j],
                            )
                        )
    data = table(dest / "planar_pairs.csv")
    ref = data[(data.dg_order == 3) & (data.fine_cubes_per_host == 4)]
    pairs = pd.DataFrame(entries)
    keys = ["case_id", "pol", "n"]
    summary = pairs.merge(
        ref[keys + ["series", "gain_dB", "P0_gain_pp", "fundamental_propagates"]],
        on=keys,
        validate="many_to_one",
    )
    if (
        len(summary) != len(entries)
        or summary.duplicated(keys + ["profile"]).any()
        or len(summary) != 2 * len(ref)
    ):
        raise ValueError("Incomplete six-face cap controls")
    summary.sort_values(keys + ["profile"]).to_csv(dest / "cap_sensitivity.csv", index=False)
    matched = summary[summary.profile == "three-row"]
    print(
        len(matched),
        "pairs, largest absolute change in gain",
        (matched.gain_dB - matched.gain_dB_box_cap).abs().max(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    folder = args.root / "operators/runtime"
    if args.report:
        clocks = read(folder, args.report)
        sensitivity(args.root, args.report, clocks)
    else:
        folder.mkdir(parents=True)
        for name, profile, indices, width in design():
            run(folder / name, profile, indices, width)


if __name__ == "__main__":
    main()
