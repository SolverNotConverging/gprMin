"""Prevent slow exchange with individual fast modes, for one stock-sphere test.

The projectors here are specific to the PEC mesh. Neither the fast time
integration nor the public interface profiles change. The slow kick map A
becomes Q A and the magnetic readout becomes A* Q, where Q is orthogonal
in the fast magnetic mass. No accumulated field is removed from the state.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from unittest.mock import patch

import h5py
import numpy as np

from gprMax import config
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.runtime import DGTDRuntime
from testing.dgtd.subgrid_stability.run_dgtd import _exterior_fractions
from . import scattering, stock_balance
from .factorial import make_case
from .scatter_batch import run
from .stock_band import CLOCKS, GRID
from .stock_clock import COUNTS
from .sweep import digest, write_json

BLOCK = {"sham": (0, 0), "first": (1, 0), "second": (0, 1), "both": (1, 1)}


def magnetic_modes(grid, path):
    """Recover the magnetic partners of the two mass-normalized electric modes."""
    geom = grid.dgtd_geometry
    op, link = geom.op, geom.link
    fast = stock_balance.FastElectric(grid, geom)
    with np.load(path, allow_pickle=False) as data:
        lam, modes = data["eigenvalue"], data["mode"]
    if modes.shape != (2, fast.size) or not np.all((36 < lam) & (lam < 39)):
        raise ValueError("Wrong mode data")
    np.testing.assert_allclose(modes @ modes.T, np.eye(2), rtol=0, atol=1e-12)
    residual = np.array([fast.symmetric(v) for v in modes]) - lam[:, None] * modes
    err = float(np.max(np.linalg.norm(residual, axis=1)))
    if not err < 1e-7:
        raise ArithmeticError("Modes do not match this operator")

    volume, boundary = [], []
    for v, value in zip(modes, lam, strict=True):
        field = fast.physical(v)
        state = fast.state.reshape(-1, 6)
        state[:, :3] = field[: fast.volume_dofs].reshape(-1, 3)
        state[:, 3:] = 0
        edge = field[fast.volume_dofs :]
        fast.trace[:] = link.drive @ edge
        fast.evaluate()
        volume.append(grid.dt / np.sqrt(value) * fast.rate)
        boundary.append(grid.dt / np.sqrt(value) * (link.faraday_shared @ edge))
    h, b = np.stack(volume), np.stack(boundary)
    np.testing.assert_array_equal(h.reshape(-1, 6)[:, :3], 0)

    # Independent magnetic mass. The volumes are vacuum tetrahedra outside the PEC.
    np.testing.assert_allclose(config.m0 * op.bulk.inverse_mass(np.arange(op.k))[:, 3:], 1)
    det = abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
    dual = (op.ref.mass @ h.reshape(2, op.k, op.n, 6)) * (config.m0 * det[:, None, None])
    dual = dual.reshape(h.shape)
    fractions = np.array(_exterior_fractions(grid.Ex.shape, link)[1])
    mass = link.storage.h
    np.testing.assert_array_equal(fractions.ravel()[mass.ids], mass.fraction)
    fractions.ravel()[mass.ids] = mass.mass
    mb = config.m0 * np.prod(grid.dl) * fractions.ravel()[link.h_ids]
    gram = dual @ h.T + (b * mb) @ b.T
    np.testing.assert_allclose(gram, np.eye(2), rtol=0, atol=1e-11)
    # Remove the last rounding error in the Gram matrix.
    normal = np.linalg.inv(np.linalg.cholesky(gram))
    h, b, dual = normal @ h, normal @ b, normal @ dual

    # The two rows of read are A* applied to the magnetic partners.
    read = (
        b + link.filter_weight * (link.faraday_shared @ (link.feedback @ h.T + link.curl @ b.T)).T
    )
    kick = read * mb
    rng = np.random.default_rng(20261216)
    r = rng.normal(size=(len(mb), 8))
    edge = link.filter_weight * (link.curl @ r)
    vol = link.magnetic_lift @ edge
    bound = r + link.faraday_shared @ edge
    rhs = dual @ vol + (b * mb) @ bound
    adjoint = np.linalg.norm(rhs - kick @ r) / np.linalg.norm(rhs)
    if not adjoint < 5e-12:
        raise ArithmeticError("Inconsistent modal kick and readout")
    return h, b, dual, b * mb, read, kick, err, float(adjoint)


class Isolation:
    def __init__(self, runtime, grid, backend, path, name):
        if not isinstance(backend, OpenMP) or runtime.graph is not None:
            raise ValueError("This diagnostic requires OpenMP")
        geom = grid.dgtd_geometry
        link = geom.link
        if geom.strides is not None or link.profile != "three-row" or not runtime.filter_readout:
            raise ValueError("Expected the public three-row Verlet exchange")
        h, b, dual, dual_b, read, kick, self.mode_error, self.adjoint_error = magnetic_modes(
            grid, path
        )
        mask = np.asarray(BLOCK[name])
        self.coordinate = np.empty((grid.iterations, 2))
        self.drive = np.empty((2 * grid.iterations, 2))
        self.i = self.j = 0
        volume = runtime.state[: geom.op.size]
        boundary = runtime.boundary_h
        outer = np.empty(len(link.outer_e_ids))
        sample_e = backend.fields(grid, "E", link.outer_e_ids, outer, store=False)
        half = runtime._outer_magnetic_half
        faraday = (grid.dt / 2) * link.faraday_exterior

        def projected_half():
            sample_e()
            coef = kick @ (faraday @ outer)
            self.drive[self.i] = coef
            self.i += 1
            half()
            volume[:] -= (mask * coef) @ h
            boundary[:] -= (mask * coef) @ b

        runtime._outer_magnetic_half = projected_half

        published = np.empty_like(boundary)
        read_h = backend.fields(grid, "H", link.h_ids, published, store=False)
        write_h = backend.fields(grid, "H", link.h_ids, published, store=True)
        original = runtime.write_h

        def projected_read():
            original()
            read_h()
            coef = dual @ volume + dual_b @ boundary
            self.coordinate[self.j] = coef
            self.j += 1
            published[:] -= (mask * coef) @ read
            write_h()
            if self.j % 400 == 0:
                print(name, self.j, "host samples of", len(self.coordinate), flush=True)

        runtime.write_h = projected_read

    def save(self, path):
        if self.i != len(self.drive) or self.j != len(self.coordinate):
            raise ValueError("Incomplete modal traces")
        if not (np.isfinite(self.coordinate).all() and np.isfinite(self.drive).all()):
            raise ArithmeticError("Nonfinite mode data")
        np.savez_compressed(path, coordinate=self.coordinate, drive=self.drive)


def measure(folder, mesh, modes, dg, name, record):
    case = make_case("pec", "axial", 90, 2, record)
    original = DGTDRuntime.__init__
    diagnostics = []

    def init(runtime, grid, backend):
        original(runtime, grid, backend)
        if 2 * runtime.steps != COUNTS[dg]["pec"]:
            raise ValueError("Unexpected clock")
        diagnostics.append(Isolation(runtime, grid, backend, modes, name))

    with patch.object(DGTDRuntime, "__init__", init):
        scattering.measure(case, "three-row", folder, mesh, None, dg_courant=dg)
    (diagnostic,) = diagnostics
    diagnostic.save(folder / "modal.npz")
    result = folder / "result.json"
    info = json.loads(result.read_text())
    with h5py.File(folder / "run.h5", "r+") as f:
        a = f["dgtd"].attrs
        a["experimental_mode_block"] = name
        a["mode_source_sha256"] = digest(modes)
    info.update(
        method="isolation-" + name,
        mode_sha256=digest(modes),
        adjoint_error=diagnostic.adjoint_error,
        mode_error=diagnostic.mode_error,
    )
    for k in ("run.h5", "modal.npz"):
        info["sha256"][k] = digest(folder / k)
    write_json(result, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("root", type=Path, help="Study root with frozen meshes and eigenvectors")
    parser.add_argument("--dg-courant", type=float, choices=CLOCKS, required=True)
    parser.add_argument("--record", type=int, choices=[1, 8], default=8)
    parser.add_argument("--block", nargs="+", choices=BLOCK, default=["both"])
    parser.add_argument("--single", choices=BLOCK)
    args = parser.parse_args()
    dg = args.dg_courant
    folder, root = args.output.resolve(), args.root.resolve()
    mesh = root / "spheres/meshes/stock-pec-standard-h8.npz"
    modes = root / f"operators/modes/three-row-{dg}/modes.npz"
    for path in (mesh, modes):
        if not path.is_file():
            raise FileNotFoundError(path)
    with patch.object(scattering, "FREQ", GRID):
        if args.single:
            measure(folder, mesh, modes, dg, args.single, args.record)
            return 0

        case = make_case("pec", "axial", 90, 2, args.record)
        jobs = {}
        for name in args.block:
            command = [
                sys.executable,
                "-m",
                "testing.dgtd.interface_matching.stock_isolation",
                str(folder / name),
                str(root),
                "--dg-courant",
                str(dg),
                "--single",
                name,
                "--record",
                str(args.record),
            ]
            jobs[name] = dict(
                group="stock-isolation",
                case=asdict(case),
                method="isolation-" + name,
                dg_courant=dg,
                mode_sha256=digest(modes),
                command=command,
            )
        return run(folder, jobs, [Path(__file__), Path(stock_balance.__file__)])


if __name__ == "__main__":
    sys.exit(main())
