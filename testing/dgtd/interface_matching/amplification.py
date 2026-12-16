"""Assemble the real CPU host-step map by applying it to every basis vector.

For the spectrum only, use a small PEC host and an explicit six-tetrahedron
vacuum cube. Center the staggered host H with a half Faraday update. Shared H
and both DG fields are already centered. The normal H at the PEC walls stays
zero for all runs. No boundary sources or interpolated output slots are state.
"""

import argparse
import csv
from functools import partial
from itertools import combinations, permutations
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.linalg import eigvals

import gprMax as g
from gprMax import config
from gprMax.dgtd.yee_storage import YeeStorage
from gprMax.solvers import Solver
from testing.dgtd.subgrid_stability.run_dgtd import SubgridEnergy, _exterior_fractions

DX = 0.003


def cube(cells):
    xyz = np.array([[i & 1, (i >> 1) & 1, i >> 2] for i in range(8)])
    tets = np.array([[0, 1 << a, (1 << a) + (1 << b), 7] for a, b, _ in permutations(range(3))])
    faces, count = np.unique(
        [sorted(f) for t in tets for f in combinations(t, 3)], axis=0, return_counts=True
    )
    faces = faces[count == 1]
    return dict(
        vertices=(3 + cells * xyz) * DX,
        tet=tets,
        tet_names=np.array(["free_space"]),
        tet_group=np.zeros(6, int),
        tri=faces,
        tri_names=np.array(["yee"]),
        tri_group=np.zeros(len(faces), int),
        gmsh_version="explicit six-tetrahedron cube",
    )


class HostStep:
    def __init__(self, solver):
        self.up = solver.updates
        grid = self.up.grid
        self.dg = solver.dgtd
        self.monitor = SubgridEnergy(grid, DX)
        self.op = self.monitor.op
        link = self.monitor.link
        self.e = [grid.Ex, grid.Ey, grid.Ez]
        self.h = [grid.Hx, grid.Hy, grid.Hz]
        e, h = (np.array(f) > 0 for f in _exterior_fractions(grid.Ex.shape, link))
        h.ravel()[link.h_ids] = False
        coord = np.indices(grid.Ex.shape)
        for a in range(3):
            for d in range(3):
                e[a] &= (coord[d] < grid.size[d]) & ((a == d) | (coord[d] > 0))
                h[a] &= (coord[d] < grid.size[d]) & ((a != d) | (coord[d] > 0))
        self.em = e
        self.hm = h
        self.z = np.sqrt(config.m0 / config.e0)
        ne, nh = int(e.sum()), int(h.sum())
        self.ends = np.cumsum([ne, nh, len(link.h_ids)])
        self.size = self.ends[-1] + self.op.size
        self.flip = np.ones(self.size)
        self.flip[ne : self.ends[-1]] = -1
        self.flip[self.ends[-1] :].reshape(-1, 6)[:, 3:] = -1

    @staticmethod
    def set_fields(arrays, mask, values):
        buffer = np.zeros(mask.shape)
        buffer[mask] = values
        for field, part in zip(arrays, buffer):
            field[:] = part

    def advance(self, x, steps=1):
        e, h, b, dg = np.split(x, self.ends)
        self.set_fields(self.e, self.em, e)
        self.set_fields(self.h, self.hm, h / self.z)
        self.dg.boundary_h[:] = b / self.z
        state = self.dg.state[: self.op.size].reshape(-1, 6)
        state[:] = dg.reshape(-1, 6)
        state[:, 3:] /= self.z
        # Map H at n to n-1/2 for the unshared Yee slots only.
        self.up.update_magnetic()
        self.set_fields(self.h, self.hm, 1.5 * h / self.z - 0.5 * np.asarray(self.h)[self.hm])
        for _ in range(steps):
            self.up.update_magnetic()
            self.dg.magnetic()
            self.up.update_electric_a()
            self.dg.electric()
        e2 = np.asarray(self.e)[self.em]
        h2 = np.asarray(self.h)[self.hm]
        self.up.update_magnetic()
        h2 += np.asarray(self.h)[self.hm]
        dg2 = state.copy()
        dg2[:, 3:] *= self.z
        return np.concatenate((e2, 0.5 * self.z * h2, self.dg.boundary_h * self.z, dg2.ravel()))

    def reverse_error(self, x, steps):
        forward = self.advance(x, steps)
        restored = self.flip * self.advance(self.flip * forward, steps)
        return np.linalg.norm(restored - x) / np.linalg.norm(x)

    def virtual_work(self, x):
        """Check both adjoints against the CPU Yee kernels and the DG curl."""
        monitor, op = self.monitor, self.op
        link = monitor.link
        dt = monitor.host_dt
        e, h, b, volume = np.split(x, self.ends)
        h, b = h / self.z, b / self.z
        volume = volume.reshape(op.k, op.n, 6).copy()
        volume[:, :, :3] = 0
        volume[:, :, 3:] /= self.z
        me = config.e0 * DX**3 * monitor.fractions[0]
        mh = config.m0 * DX**3 * monitor.fractions[1]
        mb = 2 * monitor.h_weights
        fields = np.zeros(self.em.shape)
        fields[self.em] = e
        edge = fields.ravel()[link.edge_ids]
        fields.ravel()[link.edge_ids] = 0
        read = link.curl @ b + link.feedback @ volume.ravel()

        def lift_work(amplitude):
            # Apply the actual drive to a zero volume, so no volume term
            # contaminates the face work. Do not use the assembled lift.
            monitor.state.fill(0)
            monitor.trace[:] = link.drive @ amplitude
            monitor.curl()
            rate = monitor.rate.reshape(volume.shape)
            return np.sum(
                2 * monitor.weights * np.einsum("kic,kic->kc", volume, op.ref.mass @ rate)
            )

        def relative(terms):
            return abs(sum(terms)) / sum(abs(t) for t in terms)

        fast = relative(
            [
                edge @ (me.ravel()[link.edge_ids] * read),
                (b * mb) @ (link.faraday_shared @ edge),
                lift_work(edge),
            ]
        )
        self.set_fields(self.e, self.em, fields[self.em])
        self.set_fields(self.h, self.hm, 0)
        self.up.update_magnetic()
        rate_h = np.asarray(self.h)[self.hm] / dt
        impulse = link.faraday_exterior @ fields.ravel()[link.outer_e_ids]
        correction = link.filter_weight * (link.curl @ impulse)
        impulse += link.faraday_shared @ correction
        publish = np.zeros(self.hm.shape)
        publish[self.hm] = h
        publish.ravel()[link.h_ids] = b + link.filter_weight * (link.faraday_shared @ read)
        self.set_fields(self.e, self.em, 0)
        for field, values in zip(self.h, publish):
            field[:] = values
        self.up.update_electric_a()
        rate_e = np.asarray(self.e) / dt
        slow = relative(
            [
                np.sum(fields * me * rate_e),
                (h * mh[self.hm]) @ rate_h,
                (b * mb) @ impulse,
                lift_work(correction),
            ]
        )
        return fast, slow


def analyze(solver, folder, seed, spectrum):
    from .bounds import audit

    grid = solver.updates.grid
    geom = grid.dgtd_geometry
    step = HostStep(solver)
    data = audit(grid, geom)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(step.size)
    work = np.array([step.virtual_work(rng.standard_normal(step.size)) for _ in range(16)])
    if not np.isfinite(work).all() or work.max() > 1e-11:
        raise ArithmeticError(f"Failure of power pairing {work}")
    data.update(
        size=int(step.size),
        seed=seed,
        fast_work=work[:, 0].max(),
        slow_work=work[:, 1].max(),
        reverse_one=step.reverse_error(x, 1),
        reverse_64=step.reverse_error(x, 64),
    )
    if data["reverse_64"] > 5e-11:
        raise ArithmeticError(f"Failure of time reversal {data}")
    if spectrum:
        matrix = np.empty((step.size, step.size), order="F")
        unit = np.zeros(step.size)
        for i in range(step.size):
            unit[i] = 1
            matrix[:, i] = step.advance(unit)
            unit[i] = 0
        error = np.linalg.norm(matrix @ x - step.advance(x)) / np.linalg.norm(x)
        if error > 1e-12:
            raise ArithmeticError("Linear superposition failed")
        eig = eigvals(matrix, overwrite_a=True)
        np.save(folder / "multipliers.npy", eig)
        data.update(
            superposition=error,
            radius=abs(eig).max(),
            min_radius=abs(eig).min(),
            outside=int((abs(eig) > 1 + 1e-10).sum()),
        )
        if not np.isfinite(eig).all() or data["outside"]:
            raise ArithmeticError(f"Growing mode {data}")
    return data


def experiment(folder, cells, order, profile, seed, spectrum):
    scene = g.Scene()
    scene.add(g.Domain(p1=((cells + 6) * DX,) * 3))
    scene.add(g.Discretisation(p1=(DX,) * 3))
    scene.add(g.TimeStepStabilityFactor(f=1))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.PMLThickness(thickness=0))
    scene.add(g.TimeWindow(iterations=4))
    region = g.SubGridDGTD(
        (3 * DX,) * 3,
        ((3 + cells) * DX,) * 3,
        interface_matching="none" if profile == "none" else "three-row",
    )
    region.add(g.DGTDMesh("coarser", max_frequency=8e9))
    region.add(g.DGTDSolver(field_order=order, time_integrator="verlet"))
    scene.add(region)
    folder.mkdir()
    row = dict(cells=cells, order=order, assembly=profile)
    original = Solver._solve

    def measured(solver, iterator):
        row.update(analyze(solver, folder, seed, spectrum))
        original(solver, iterator)

    with (
        patch("gprMax.dgtd.runtime.read_mesh", return_value=cube(cells)),
        patch("gprMax.dgtd.coupling.YeeStorage", partial(YeeStorage, assembly=profile)),
        patch.object(Solver, "_solve", measured),
    ):
        g.run(
            scenes=[scene],
            outputfile=folder / "box",
            cpu_precision="double",
            hide_progress_bars=True,
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cells", type=int, default=2)
    parser.add_argument("--order", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--profiles", nargs="+", default=["none", "dual", "interior", "tensor"])
    parser.add_argument("--reverse-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "amplification.csv").open("x", newline="") as file:
        writer = None
        for profile in args.profiles:
            row = experiment(
                args.output / profile,
                args.cells,
                args.order,
                profile,
                args.seed,
                not args.reverse_only,
            )
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
