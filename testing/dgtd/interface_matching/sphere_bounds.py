"""Check lossless step limits with the actual sphere meshes and exterior Yee rows.

Retain the full host dimensions. Omit the split PML updates and close
the outer walls with PEC, exactly as in the cavity curl test. This
isolates the lossless coupling and does not certify the PML.
"""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

import gprMax as g
from gprMax.dgtd.mesh_output import MeshOutput
from .bounds import audit
from .scatter_batch import label, inspect
from .scattering import Case, build
from .sweep import digest


def verify_setup(grid, record, raw):
    geometry = grid.dgtd_geometry
    with h5py.File(raw / "run.h5") as h:
        dg = h["dgtd"]
        if (
            geometry.op.mesh_hash != dg.attrs["mesh_sha256"]
            or geometry.op.mesh_hash != record["mesh"]
        ):
            raise ValueError("Different scatterer mesh")
        for name in (
            "interface_matching",
            "host_dt",
            "dt",
            "substeps_per_half_step",
            "interface_bound_s2_inv",
            "exchange_filter_s2",
            "order",
        ):
            if geometry.metadata[name] != dg.attrs[name]:
                raise ValueError(f"Changed operational value {name}")
        if geometry.link.storage is not None:
            data = dg["yee_storage"]
            storage = geometry.link.storage
            np.testing.assert_array_equal(storage.rows, data["rows"][:])
            for key, part in (("E", storage.e), ("H", storage.h)):
                for attr in ("ids", "mass", "fraction"):
                    np.testing.assert_array_equal(getattr(part, attr), data[f"{key}_{attr}"][:])
        if 2 * geometry.steps != record["n"] or geometry.dt != record["fine_dt"]:
            raise ValueError("Different fast clock")


def rebuild(folder, source, manifest, case, method, evaluate, *, name=None, dg_courant=None):
    """Evaluate a lossless operator on the exact mesh and clock in a field record."""
    key = label(case) + "-" + (name or method)
    base = source / key
    info = inspect(base, manifest["jobs"][key])
    if info != manifest["completed"][key]:
        raise ValueError("Incorrect scattering metadata")
    path = Path(info["mesh_file"])
    with np.load(path, allow_pickle=False) as z:
        mesh = dict(z)
    scene = build(case, method, dg_courant=dg_courant)[0]
    row = dict(
        run=key,
        method=method,
        band=case.band,
        target=case.target,
        order=case.order,
        width=2 * case.half,
        host=2 * case.center,
        input_sha256=digest(path),
    )

    def inspect_geometry(output, name, *, yee_grid):
        if output is not yee_grid.dgtd_geometry.mesh_output:
            raise ValueError("Unexpected geometry preview")
        verify_setup(yee_grid, info, base)
        row.update(evaluate(yee_grid, yee_grid.dgtd_geometry))

    # Frozen connectivity lacks Gmsh's original preview bytes. Use the
    # geometry-only callback for the operator check in place of a preview.
    with (
        patch("gprMax.dgtd.runtime.read_mesh", return_value=mesh),
        patch.object(MeshOutput, "write_preview", inspect_geometry),
    ):
        g.run(
            scenes=[scene],
            outputfile=folder / key,
            geometry_only=True,
            cpu_precision="double",
            allow_underresolved=not case.stock,
            hide_progress_bars=True,
        )
    return row


def one(folder, source, manifest, case, method):
    row = rebuild(folder, source, manifest, case, method, audit)
    if not {"slow_squared", "fast_upper"} <= row.keys():
        raise ValueError("Geometry callback was skipped")
    if not (
        row["min_e"] > 0
        and row["min_h"] > 0
        and row["slow_residual"] < 1e-8
        and row["block_check"] < 1e-11
        and 0 <= row["contract"] <= 1
    ):
        raise ArithmeticError(f"Invalid check for {row['run']}")
    return row


def report(root, folder, dest):
    """Check all four paired studies and link each row to the original field record."""
    import pandas as pd

    # Parse the two clocks exactly as the JSON reader does for a bitwise check.
    table = pd.read_csv(folder / "sphere_bounds.csv", converters={"dt": float, "host_dt": float})
    expected = {
        (batch, band, order, target, method)
        for batch, band, order in (
            ("spheres", "stock", 2),
            ("spheres", "coarse", 2),
            ("p3-controls", "coarse", 3),
            ("refined", "coarse", 2),
        )
        for target in ("pec", "ghost")
        for method in ("none", "three-row")
    }
    keys = zip(table.batch, table.band, table.order, table.target, table.method)
    if set(keys) != expected or len(table) != len(expected):
        raise ValueError("Missing or repeated sphere operator")
    if (
        not np.isfinite(table.select_dtypes("number")).all().all()
        or not (
            (table.min_e > 0)
            & (table.min_h > 0)
            & (table.slow_residual < 1e-8)
            & (table.block_check < 1e-11)
            & (table.slow_squared > 0)
            & (table.fast_upper > 0)
            & table.contract.between(0, 1)
        ).all()
    ):
        raise ArithmeticError("Invalid scatterer operator")
    np.testing.assert_allclose(
        table.fast_upper, table.volume_upper + table.shared_upper, rtol=1e-14
    )
    for _, pair in table.groupby(["batch", "band", "target"]):
        for column in ("mesh_hash", "input_sha256", "tetrahedra", "host_dt", "width", "host"):
            if pair[column].nunique() != 1:
                raise ValueError(f"Unpaired sphere operator {column}")
    for row in table.itertuples():
        path = root / row.batch / row.run
        info = json.loads((path / "result.json").read_text())
        case = Case(**info["case"])
        if (
            row.run != label(case) + "-" + info["method"]
            or row.method != info["method"]
            or row.target != case.target
            or row.order != case.order
            or row.band != case.band
            or row.host != case.center * 2
            or row.width != case.half * 2
            or row.input_sha256 != info["mesh_file_sha256"]
            or row.mesh_hash != info["mesh"]
            or digest(path / "run.h5") != info["sha256"]["run.h5"]
        ):
            raise ValueError(f"Wrong sphere operator for {path}")
        np.testing.assert_array_equal(
            [row.tetrahedra, row.n, row.dt, row.host_dt, row.corrected_e, row.corrected_h],
            [info[k] for k in ("tets", "n", "fine_dt", "dt", "corrected_e", "corrected_h")],
        )
    table["below_verlet_limit"] = (table.slow_squared < 4) & (table.fast_upper < 4)
    dest.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest / "sphere_bounds.csv", index=False)
    print(table.groupby(["band", "method"])[["slow_squared", "fast_upper"]].max())
    print(int(table.below_verlet_limit.sum()), "of", len(table), "below both limits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--batches", nargs="+", default=["spheres"])
    parser.add_argument("--report", type=Path, help="Validate an existing full set of operators")
    args = parser.parse_args()
    if args.report is not None:
        return report(args.root, args.folder, args.report)
    args.folder.mkdir(parents=True, exist_ok=False)
    writer = None
    with (args.folder / "sphere_bounds.csv").open("x", newline="") as output:
        for batch in args.batches:
            source = args.root / batch
            manifest = json.loads((source / "manifest.json").read_text())
            if manifest["status"] != "complete" or manifest["failed"]:
                raise ValueError("Incomplete sphere study")
            for item in manifest["completed"].values():
                case = Case(**item["case"])
                if (
                    case.target != "pec"
                    or case.direction != "axial"
                    or case.psi != 90
                    or item["method"] != "none"
                ):
                    continue
                if (
                    case.record != 1
                    or case.quadrature != 12
                    or case.pml != (6 if case.stock else 8)
                ):
                    continue
                for target in ("pec", "ghost"):
                    for method in ("none", "three-row"):
                        tested = replace(case, target=target)
                        print("Evaluating", batch, label(tested), method, flush=True)
                        row = one(args.folder, source, manifest, tested, method)
                        row["batch"] = batch
                        if writer is None:
                            writer = csv.DictWriter(output, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        output.flush()
                        print(row, flush=True)
    if writer is None:
        raise ValueError("No axial cases found")


if __name__ == "__main__":
    main()
