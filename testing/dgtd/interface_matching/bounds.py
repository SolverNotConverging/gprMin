"""Six-face slow spectrum and independent DG block-norm bound for PEC cavities."""

import argparse
import csv
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.runtime import DGGeometry
from gprMax.dgtd.yee_storage import YeeStorage
from testing.dgtd.subgrid_stability.run_dgtd import _exterior_fractions, run


def slow_curl(grid, geometry):
    """Whiten the actual finite PEC stencil, retaining boundary H before the contraction."""
    link = geometry.link
    shape = grid.Ex.shape
    e, h = map(np.array, _exterior_fractions(shape, link))
    incidence = h.copy()
    if link.storage is not None:
        for field, storage in ((e, link.storage.e), (h, link.storage.h)):
            field.ravel()[storage.ids] = storage.mass
    e.ravel()[link.edge_ids] = 0
    ijk = np.indices(shape)
    for c in range(3):
        # Tangential PEC field is fixed at zero. Drop padding in the other directions.
        for a in range(3):
            e[c][(ijk[a] >= grid.size[a]) | ((ijk[a] == 0) & (a != c))] = 0
            h[c][(ijk[a] >= grid.size[a]) & (a != c)] = 0
    indices = np.full(e.shape, -1, dtype=int)
    indices[e > 0] = np.arange(np.count_nonzero(e))
    rows, cols, values = [], [], []
    count = 0
    for c in range(3):
        ids = np.where(h[c] > 0)
        positions = np.array(ids)
        a, b = (c + 1) % 3, (c + 2) % 3
        factor = grid.dt * link.speed * incidence[c][ids] / np.sqrt(h[c][ids])
        for d, component, sign in ((a, b, -1), (b, a, 1)):
            for increment in (0, 1):
                coord = positions.copy()
                coord[d] += increment
                dest = (component, *coord)
                target = indices[dest]
                mask = target >= 0
                rows.append(count + np.flatnonzero(mask))
                cols.append(target[mask])
                values.append(
                    (2 * increment - 1)
                    * sign
                    * factor[mask]
                    / (grid.dl[d] * np.sqrt(e[dest][mask]))
                )
        count += len(ids[0])
    return coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(count, np.count_nonzero(e)),
    ).tocsr()


def dg_norm(geometry):
    """Bound the mass-scaled volume rate using a matrix of block spectral norms.

    Color columns so no two elements in a color contribute to the same
    output cell. Recover all neighbor blocks from the live centered kernel
    and test the reconstruction on an independent seeded vector.
    """
    op = geometry.op
    ids = np.arange(op.k)
    neighbors = np.column_stack((ids, op.plus[:, :, 0] // op.n))
    supports = [set(line[line >= 0]) for line in neighbors]
    groups = []
    for j, support in enumerate(supports):
        for columns, rows in groups:
            if not rows.intersection(support):
                columns.append(j)
                rows.update(support)
                break
        else:
            groups.append(([j], support.copy()))
    state, rate = np.zeros(op.size), np.zeros(op.size)
    trace = np.zeros(geometry.link.drive.shape[0])
    action = OpenMP(1).maxwell(op, state, trace, np.zeros(24 * op.k * op.nf), rate)
    determinant = abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
    root = np.sqrt(determinant[:, None, None] / op.bulk.inverse_mass(ids)[:, None, :])
    upper = np.linalg.cholesky(op.ref.mass).T
    inverse = np.linalg.inv(upper)

    def apply(values):
        state.reshape(op.k, op.n, 6)[:, :, :3] = (inverse @ values) / root[:, :, :3]
        action()
        return geometry.dt * ((upper @ rate.reshape(op.k, op.n, 6)[:, :, 3:]) * root[:, :, 3:])

    basis = np.eye(3 * op.n).reshape(-1, op.n, 3)
    norms = np.zeros((op.k, op.k))
    rand = np.random.default_rng(20261215).normal(size=(op.k, op.n, 3))
    reference = apply(rand)
    test = np.zeros((op.k, 3 * op.n))
    values = np.zeros_like(rand)
    for columns, _ in groups:
        pairs = [(i, j) for j in columns for i in supports[j]]
        dest, src = np.array(pairs).T
        blocks = np.empty((len(pairs), 3 * op.n, 3 * op.n))
        for l, vec in enumerate(basis):
            values[columns] = vec
            blocks[:, :, l] = apply(values)[dest].reshape(len(dest), -1)
        values[columns] = 0
        norms[dest, src] = np.linalg.norm(blocks, ord=2, axis=(1, 2))
        test[dest] += np.einsum("ijk,ik->ij", blocks, rand[src].reshape(len(src), -1))
    residual = np.linalg.norm(test.ravel() - reference.ravel()) / np.linalg.norm(reference)
    if residual > 1e-12:
        raise ArithmeticError("Inconsistent DG block extraction")
    return np.linalg.norm(norms, 2) ** 2, residual


def audit(grid, geometry):
    link = geometry.link
    curl = slow_curl(grid, geometry)
    gram = curl.T @ curl
    start = np.random.default_rng(1).normal(size=gram.shape[0])
    eig, vec = eigsh(gram, k=1, which="LA", tol=1e-11, v0=start)
    residual = np.linalg.norm(gram @ vec - eig * vec)
    volume, check = dg_norm(geometry)
    shared = geometry.metadata["interface_bound_s2_inv"] * geometry.dt**2
    result = dict(
        slow_squared=float(eig[0]),
        slow_residual=residual,
        fast_upper=volume + shared,
        volume_upper=volume,
        shared_upper=shared,
        block_check=check,
        contract=link.filter_weight * geometry.metadata["interface_bound_s2_inv"],
        mesh_hash=geometry.op.mesh_hash,
        tetrahedra=geometry.op.k,
        n=2 * geometry.steps,
        dt=geometry.dt,
        host_dt=grid.dt,
    )
    if link.storage:
        result.update(
            min_e=link.storage.e.mass.min(),
            min_h=link.storage.h.mass.min(),
            corrected_e=geometry.metadata["interface_corrected_e"],
            corrected_h=geometry.metadata["interface_corrected_h"],
        )
    else:
        result.update(min_e=0.5, min_h=0.5, corrected_e=0, corrected_h=0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--boxes", nargs="+", type=int, default=[2, 4])
    parser.add_argument("--profiles", nargs="+", default=["none", "dual", "interior", "tensor"])
    parser.add_argument(
        "--material", choices=["vacuum", "loaded", "pec", "graded", "aligned"], default="vacuum"
    )
    args = parser.parse_args()
    options = {} if args.material == "vacuum" else {args.material: True}
    if args.material == "aligned":
        options = {"match_yee": True}
    args.folder.mkdir(parents=True, exist_ok=False)
    original = DGGeometry.__init__
    with (args.folder / "bounds.csv").open("x", newline="") as f:
        writer = None
        for box in args.boxes:
            for mode in args.profiles:
                row = dict(material=args.material, box_cells=box, assembly=mode)

                def record(geometry, grid, **kwargs):
                    original(geometry, grid, **kwargs)
                    row.update(audit(grid, geometry))

                with (
                    patch.object(DGGeometry, "__init__", record),
                    patch("gprMax.dgtd.coupling.YeeStorage", partial(YeeStorage, assembly=mode)),
                ):
                    run(
                        args.folder / f"{box}-{mode}",
                        2,
                        4,
                        2,
                        host_courant=1.0,
                        box_cells=box,
                        interface_matching="none" if mode == "none" else "three-row",
                        **options,
                    )
                print(row, flush=True)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    main()
