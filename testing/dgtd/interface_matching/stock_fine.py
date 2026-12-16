"""Resolve the stock sphere's late 4 GHz field on the actual DG clock.

Observe electric samples just after the central Verlet shear. The host can
only distinguish frequencies modulo 1 / T. Keep the transform at each of
the n fine phases so the aliased contributions can be separated afterwards.
"""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from gprMax.dgtd.runtime import DGTDRuntime
from . import factorial
from .scatter_batch import run
from .scattering import measure
from .sweep import digest, write_json

TONE = 4e9
START = 3.2e-9
VARIANTS = ("none", "three-row", "temporal", "spatial", "combined")


def phases(count, dt, n, frequency=TONE, start=START):
    """A common host Hann window for every phase, normalized by its sum."""
    first = int(np.ceil(start / dt))
    if count - first < 4 or n < 2:
        raise ValueError("The late-time interval must contain complete host samples")
    time = dt * (np.arange(count)[:, None] + np.arange(1, n + 1) / n)
    taper = np.zeros(count)
    taper[first:] = np.hanning(count - first)
    taper /= taper.sum()
    return taper[:, None] * np.exp(-2j * np.pi * frequency * time)


def unfold(values):
    """Transform phase samples 1 through n, retaining negative frequencies."""
    n = len(values)
    q = np.rint(np.fft.fftfreq(n) * n).astype(int)
    shift = np.exp(-2j * np.pi * q / n).reshape((n,) + (1,) * (values.ndim - 1))
    spectrum = shift * np.fft.fft(values, axis=0) / n
    np.testing.assert_allclose(spectrum.sum(axis=0), values[-1], rtol=1e-11, atol=1e-15)
    return q, spectrum


class FineSamples:
    def __init__(self, runtime, grid, probe_elements=()):
        geom = grid.dgtd_geometry
        if geom.strides is not None or runtime.graph is not None:
            raise ValueError("Use the uniform CPU Verlet path for fine sampling")
        op = geom.op
        self.k, self.ndof = op.k, op.n
        self.volume = runtime.state[: op.size].reshape(op.k, op.n, 6)[:, :, :3]
        self.edge = runtime.state[op.size :]
        self.dt = grid.dt
        self.n = 2 * runtime.steps
        self.count = grid.iterations
        self.weight = phases(grid.iterations, self.dt, self.n)
        self.local = np.zeros((self.n, *self.volume.shape), complex)
        self.shared = np.zeros((self.n, len(self.edge)), complex)
        self.mass = op.ref.mass
        self.determinant = abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
        self.edge_ids = geom.link.edge_ids
        self.step = 0
        # Keep a separate raw time history for a direct Fourier check.
        rng = np.random.default_rng(20261216)
        self.tets = np.sort(rng.choice(op.k, 16, replace=False))
        self.edges = np.sort(rng.choice(len(self.edge), 48, replace=False))
        self.history = np.empty((self.n * self.count, 96))
        self.probes = np.asarray(probe_elements, dtype=int)
        if (
            np.any(self.probes < 0)
            or np.any(self.probes >= op.k)
            or len(np.unique(self.probes)) != len(self.probes)
        ):
            raise ValueError("Expected distinct in-range tetrahedron indices")
        if self.probes.size:
            self.probe_fields = np.empty((self.n * self.count, len(self.probes), op.n, 3))
        runtime.verlet[2].append(self.sample)

    def sample(self):
        k, j = divmod(self.step, self.n)
        w = self.weight[k, j]
        if w:
            self.local[j] += w * self.volume
            self.shared[j] += w * self.edge
        self.history[self.step, :48] = self.volume[self.tets, 0].ravel()
        self.history[self.step, 48:] = self.edge[self.edges]
        if self.probes.size:
            self.probe_fields[self.step] = self.volume[self.probes]
        self.step += 1
        if self.step % (200 * self.n) == 0:
            print(self.step, "fine samples of", self.history.shape[0], flush=True)

    def save(self, path):
        if self.step != self.n * self.count:
            raise ValueError("Incomplete fine trace")
        q, electric = unfold(self.local)
        _, edge = unfold(self.shared)
        values = dict(
            tone=TONE,
            start=START,
            dt=self.dt,
            n=self.n,
            steps=self.count,
            q=q,
            frequency=TONE + q / self.dt,
            electric=electric,
            edge=edge,
            mass=self.mass,
            determinant=self.determinant,
            edge_ids=self.edge_ids,
            tets=self.tets,
            edges=self.edges,
            history=self.history,
        )
        if self.probes.size:
            values.update(probe_elements=self.probes, probe_fields=self.probe_fields)
        if not all(np.isfinite(x).all() for x in values.values()):
            raise ArithmeticError("Nonfinite fine field")
        np.savez_compressed(path, **values)


def observe(root, mesh, name, case, *, dg_courant=None, probe_elements=()):
    if not mesh.is_file():
        raise FileNotFoundError(mesh)
    original = DGTDRuntime.__init__
    recordings = []

    def init(runtime, grid, backend):
        original(runtime, grid, backend)
        recordings.append(FineSamples(runtime, grid, probe_elements))

    with patch.object(DGTDRuntime, "__init__", init), factorial.control(name) as method:
        measure(case, method, root, mesh, None, dg_courant=dg_courant)
    (recording,) = recordings
    path = root / "fine.npz"
    recording.save(path)
    result = root / "result.json"
    info = json.loads(result.read_text())
    info["sha256"][path.name] = digest(path)
    write_json(result, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("meshes", type=Path)
    parser.add_argument("--order", type=int, choices=(2, 3), default=2)
    parser.add_argument("--stock-record", type=int, default=8)
    parser.add_argument("--dg-courant", type=float, help="Change only the DG stability factor")
    parser.add_argument(
        "--probe-elements",
        nargs="+",
        type=int,
        default=(),
        help="Record all E components at these PEC tetrahedra (zero based)",
    )
    parser.add_argument("--single", nargs=4, metavar=("NAME", "TARGET", "DIRECTION", "PSI"))
    parser.add_argument("--targets", choices=("ghost", "pec"), nargs="+", default=["pec", "ghost"])
    parser.add_argument("--variants", choices=VARIANTS[2:], nargs="*", default=VARIANTS[2:])
    args = parser.parse_args()
    root, bank = args.output.resolve(), args.meshes.resolve()
    if args.stock_record < 3:
        raise ValueError("The transform starts after 3.2 ns")
    if args.single:
        name, target, direction, psi = args.single
        case = factorial.make_case(target, direction, int(psi), args.order, args.stock_record)
        probes = args.probe_elements if target == "pec" else ()
        observe(root, bank, name, case, dg_courant=args.dg_courant, probe_elements=probes)
        return 0
    jobs = factorial.jobs_for(
        root, bank, None, args.order, ["axial"], args.variants, args.stock_record
    )
    selected = {}
    for target in args.targets:
        for key, job in jobs.items():
            if job["case"]["target"] != target:
                continue
            job["group"] = "stock-fine"
            job["command"][2] = "testing.dgtd.interface_matching.stock_fine"
            if args.dg_courant is not None:
                job["command"].extend(["--dg-courant", str(args.dg_courant)])
            if args.probe_elements and target == "pec":
                job["command"].extend(["--probe-elements", *map(str, args.probe_elements)])
            selected[key] = job
    return run(root, selected, [Path(__file__), Path(factorial.__file__)])


if __name__ == "__main__":
    sys.exit(main())
