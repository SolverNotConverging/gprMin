"""Drive the compiled 3-D host updates with the independently marched DG port.

Extract center lines from all six faces of an actual box. Impose transverse
Bloch shifts in two ghost planes of a narrow Yee strip. The DG port is
computed once from the measured stack, then driven by the new Yee fields.
"""

import argparse
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import gprMax as g
from gprMax import config
from gprMax.cython.fields_updates_normal import update_electric, update_magnetic
from gprMax.dgtd.matching import WHITNEY
from gprMax.solvers import Solver

from .echo_bound import RECORDS
from .modal import Wave
from .runtime_probe import DX, mesh
from .sweep import digest, write_json
from .transient import advance_port, extract, march
from .transient_report import kernels

SOURCE = 18


def normal(axis, sign, count, link, coefficients):
    """Transplant the three rows into a long uniform strip in the same direction."""
    if sign not in (-1, 1) or axis not in range(3) or count < 5:
        raise ValueError("Invalid normal or depth")
    # Local axes x, y, z. The local x axis points into the box.
    axes = (axis, (axis + 1) % 3, (axis + 2) % 3)
    shape = [3, 3, 3]
    shape[axis] = count + 3
    ids = np.full((6, *shape), link.background_id, dtype=coefficients.ID.dtype)
    center = (link.lo + link.hi) // 2
    boundary = link.lo[axis] if sign == 1 else link.hi[axis]
    origin = count + 1 if sign == 1 else 1
    layout = tuple(a + group for group in (0, 3) for a in axes)
    lines = []
    for component, half in zip(layout, (True, False, False, False, True, True), strict=True):
        offset = int(half and sign == 1)
        # Copy only j = 0, 1, 2. The ordinary tail can extend past the grid.
        near = [*center]
        near[axis] = boundary - offset - sign * np.arange(3)
        here = [1, 1, 1]
        here[axis] = origin - offset - sign * np.arange(3)
        ids[(component, *here)] = coefficients.ID[(component, *near)]
        start = origin - offset
        lines.append((component, slice(start, start - sign * count, -sign)))
    return ids, axes, lines


def extend_pair(center, target, angle):
    """Real and imaginary runs of a one-cell transverse phase shift."""
    c, s = np.cos(angle), np.sin(angle)
    target[0] = c * center[0] - s * center[1]
    target[1] = s * center[0] + c * center[1]


def evolve(wave, steps, source, readout, ids, axes, lines, coefficients, sign, impedance):
    """Evolve real quadratures in native units. Return both electric basis channels."""
    shape = ids.shape[1:]
    size = tuple(k - 1 for k in shape)
    state = np.zeros((2, 6, *shape))
    local = state.transpose((0, 1, *(2 + a for a in axes)))
    center = local[:, :, :, 1, 1]
    ex, ey, ez, _, hy, hz = [center[:, component, line] for component, line in lines]
    phases = np.exp(0.5j * np.array([wave.ky, wave.kz]))
    forward = np.expm1(1j * np.array([wave.ky, wave.kz]))
    transverse = phases[:, None] * wave.basis
    rotate = transverse.conj().T
    t = wave.t
    fields = np.zeros((steps, source - 1, 4, 2), complex)
    kicks = np.zeros((steps, 2, 2), complex)

    def quadrature(array):
        return array[0] + 1j * array[1]

    def force():
        # Evaluate the two exterior differences in Cartesian components.
        adjacent = np.array([quadrature(ey[:, 1]), quadrature(ez[:, 1])])
        return rotate @ (adjacent + sign * forward * quadrature(ex[:, 0]))

    def update(kernel, group, shift, table):
        # Only forward E neighbors enter Faraday, only backward H neighbors Ampere.
        # All transverse ghost values are discarded before their next use.
        v = local[:, group, :, :, :]
        extend_pair(v[:, :, :, 1, 1], v[:, :, :, 1 + shift, 1], shift * wave.ky)
        extend_pair(v[:, :, :, 1, 1], v[:, :, :, 1, 1 + shift], shift * wave.kz)
        for part in state:
            kernel(*size, -1, 1, table, ids, *part)

    time = np.arange(steps)
    pulse = np.sin(np.pi * np.minimum(1, time / (0.60 * steps))) ** 8 * np.exp(
        -1j * wave.w * t * time
    )
    planes = slice(1, source)
    for j in range(2):
        state.fill(0)
        for i, amplitude in enumerate(pulse):
            a = amplitude * transverse[:, j]
            ey[:, source] += a[0].real, a[0].imag
            ez[:, source] += a[1].real, a[1].imag
            fields[i, :, :2, j] = (
                rotate @ np.stack([quadrature(ey[:, planes]), quadrature(ez[:, planes])])
            ).T
            kicks[i, :, j] = 0.5 * t * force()
            update(update_magnetic, slice(0, 3), 1, coefficients.updatecoeffsH)
            v = np.einsum("iab,ib->a", readout[: i + 1], kicks[: i + 1, :, j][::-1])
            a = sign * (transverse @ v) / impedance
            hz[:, 0] = a[0].real, a[0].imag
            hy[:, 0] = -a[1].real, -a[1].imag
            magnet = np.stack([quadrature(hz[:, : source - 1]), -quadrature(hy[:, : source - 1])])
            fields[i, :, 2:, j] = sign * impedance * (rotate @ magnet).T
            update(update_electric, slice(3, 6), -1, coefficients.updatecoeffsE)
            kicks[i, :, j] += 0.5 * t * force()
    return fields, kicks


def observe(solver, inputs, steps, folder, output):
    case, depth, n, _, impulse = inputs
    wave = Wave(case)
    grid = solver.updates.grid
    geom = grid.dgtd_geometry
    link = geom.link
    units = 1 / (DX * np.sqrt(config.m0 * config.e0))
    impedance = np.sqrt(config.m0 / config.e0)
    if 2 * solver.dgtd.steps != n:
        raise ValueError("Mismatched box and pulse fine steps")
    rows = WHITNEY if link.storage is None else link.storage.rows
    alpha = link.filter_weight * units**2
    # Use the recorded fine impulse at its own time spacing. Use the actual
    # host step including rounding in the exterior and reference marches.
    h = wave.t / n
    np.testing.assert_allclose(grid.dt * units, wave.t, atol=2e-12, rtol=0)
    wave.t = grid.dt * units
    readout, _ = advance_port(impulse[: n * steps], rows, n, h, alpha, wave.q)
    reference, slow = march(wave, steps, SOURCE, rows, readout)
    ref, _, _, _ = extract(wave, reference, range(4, 9))
    table = solver.updates.bulk_coefficients
    count = steps + SOURCE + 2
    for axis, sign in product(range(3), (1, -1)):
        ids, axes, lines = normal(axis, sign, count, link, table)
        fields, kicks = evolve(
            wave, steps, SOURCE, readout, ids, axes, lines, table, sign, impedance
        )
        measured, _, fit, cond = extract(wave, fields, range(4, 9))
        error = dict(
            fields_max=abs(fields - reference).max(),
            fields_rel=np.linalg.norm(fields - reference) / np.linalg.norm(reference),
            kicks_max=abs(kicks - slow).max(),
            amplitude_error=abs(measured - ref).max(),
        )
        face = "xyz"[axis] + ("min" if sign == 1 else "max")
        print(link.profile, face, error, flush=True)
        if not np.isfinite(list(error.values())).all() or max(error.values()) > 1e-9:
            raise ArithmeticError(f"Compiled host disagreement on {face}")
        file = folder / f"{face}.npz"
        np.savez_compressed(
            file,
            fields=fields,
            kicks=kicks,
            reference=reference,
            slow=slow,
            R=measured,
            expected=ref,
            ids=ids,
            updatecoeffsE=table.updatecoeffsE,
            updatecoeffsH=table.updatecoeffsH,
            rows=rows,
            readout=readout,
        )
        for j, pol in enumerate(("TM", "TE")):
            co, cross = measured[j, j], measured[1 - j, j]
            output.append(
                dict(
                    case_id=case["case_id"],
                    face=face,
                    profile=link.profile,
                    pol=pol,
                    steps=steps,
                    source=SOURCE,
                    n=n,
                    depth=depth,
                    alpha=alpha,
                    T=wave.t,
                    h=h,
                    mesh=geom.metadata["mesh_sha256"],
                    sha256=digest(file),
                    co_re=co.real,
                    co_im=co.imag,
                    cross_re=cross.real,
                    cross_im=cross.imag,
                    total_dB=10 * np.log10(abs(co) ** 2 + abs(cross) ** 2),
                    fit_residual=fit,
                    condition=cond,
                    **error,
                )
            )


def run_box(folder, profile, case, measure):
    """Use the installed solver's actual box setup and inspect the prepared updates."""
    wave = Wave(case)
    scene = g.Scene()
    width = 2
    extent = (width + 6) * DX
    for item in (
        g.Domain(p1=(extent,) * 3),
        g.Discretisation(p1=(DX,) * 3),
        g.TimeStepStabilityFactor(f=float(case["host_courant_factor"])),
        g.OMPThreads(n=1),
        g.PMLThickness(thickness=0),
        g.TimeWindow(iterations=2),
    ):
        scene.add(item)
    region = g.SubGridDGTD((3 * DX,) * 3, ((3 + width) * DX,) * 3, interface_matching=profile)
    region.add(g.DGTDMesh("coarser", max_frequency=8e9))
    region.add(g.DGTDSolver(field_order=wave.p, time_integrator="verlet"))
    scene.add(region)
    # Use the same fine-cube triangulation as the matrix impulse.
    data = mesh(wave.r * width, 1)
    data["vertices"] = 3 * DX + width * (data["vertices"] - 3 * DX)
    folder.mkdir()

    with (
        patch("gprMax.dgtd.runtime.read_mesh", return_value=data),
        patch.object(Solver, "_solve", measure),
    ):
        g.run(
            scenes=[scene],
            outputfile=folder / "box",
            cpu_precision="double",
            hide_progress_bars=True,
        )


def simulate(folder, profile, inputs, steps, output):
    def measure(solver, iterator):
        observe(solver, inputs, steps, folder, output)

    run_box(folder, profile, inputs[0], measure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--impulses", nargs="+", type=Path)
    parser.add_argument("--symmetry-depth", type=int)
    parser.add_argument("--pilot", type=int)
    mode.add_argument("--report", nargs=2, type=Path)
    args = parser.parse_args()

    if args.report:
        from .planar_report import table

        tables = []
        for key, root in zip(RECORDS, args.report, strict=True):
            index = json.loads((root / "summary.json").read_text())
            file = root / "host.csv"
            if index["sha256"] != digest(file) or index["source"] != digest(Path(__file__)):
                raise ValueError("Changed host comparison")
            data = table(file)
            if not np.isfinite(data.select_dtypes("number")).all().all():
                raise ValueError("Nonfinite host comparison")
            for profile in ("none", "three-row"):
                if digest(root / profile / "box.h5") != index["boxes"][profile]:
                    raise ValueError("Changed box geometry")
            expected = set(
                product(
                    ("none", "three-row"),
                    ("TM", "TE"),
                    ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"),
                )
            )
            depth, steps = RECORDS[key]
            for row in data.itertuples():
                expected.remove((row.profile, row.pol, row.face))
                if (row.case_id, row.depth, row.steps) != (key, depth, steps):
                    raise ValueError("Unexpected host comparison")
                saved = root / row.profile / f"{row.face}.npz"
                if row.sha256 != digest(saved):
                    raise ValueError("Changed host fields")
                if row.pol == "TM":
                    with np.load(saved, allow_pickle=False) as f:
                        if not all(np.isfinite(f[k]).all() for k in f.files):
                            raise ValueError("Nonfinite native samples")
                        np.testing.assert_allclose(f["fields"], f["reference"], atol=1e-9, rtol=0)
                        np.testing.assert_allclose(f["kicks"], f["slow"], atol=1e-9, rtol=0)
                        np.testing.assert_allclose(f["R"], f["expected"], atol=1e-9, rtol=0)
            if expected:
                raise ValueError("Incomplete host comparison")
            tables.append(data)
        result = pd.concat(tables, ignore_index=True)
        result.to_csv(args.path / "native_strip.csv", index=False)
        print(
            result.groupby("case_id")[
                ["fields_max", "fields_rel", "kicks_max", "amplitude_error"]
            ].max()
        )
    else:
        samples = list(
            kernels(args.impulses, symmetry_depth=args.symmetry_depth, symmetry_checks=[])
        )
        inputs = samples[-1]
        if not args.pilot and RECORDS[inputs[0]["case_id"]] != (inputs[1], inputs[3]):
            parser.error("Need the longest stack")
        steps = args.pilot or inputs[3]
        if not 4 <= steps <= inputs[3]:
            parser.error("Bad pulse length")
        folder = args.path
        folder.mkdir()
        output = []
        for name in ("none", "three-row"):
            simulate(folder / name, name, inputs, steps, output)
        file = folder / "host.csv"
        pd.DataFrame(output).to_csv(file, index=False)
        write_json(
            folder / "summary.json",
            dict(
                source=digest(Path(__file__)),
                sha256=digest(file),
                boxes={p: digest(folder / p / "box.h5") for p in ("none", "three-row")},
                inputs=[path.name for path in args.impulses],
                symmetry_depth=args.symmetry_depth,
            ),
        )


if __name__ == "__main__":
    main()
