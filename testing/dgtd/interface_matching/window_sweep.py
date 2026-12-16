"""Observe the long-lived response of a PEC sphere at successive NTFF cutoffs.

A rectangular DFT can be read at any complete sample. Make copies of the
live monitor and finalize only those copies. Compare with independent short
runs and the unmodified production output at the end of the full record.
"""

import argparse
from copy import copy
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from gprMax.dgtd import INTERFACE_MATCHING
from .scatter_batch import label, run
from .scattering import Case, measure
from .sweep import REPO, digest, write_json


def cutoffs(factor, dt, base=1.6e-9):
    """Use the same round-up convention as TimeWindow."""
    lengths = {
        1,
        2,
        4,
        8,
        16,
        32,
        factor,
        *range(12, 65, 4),
        *range(72, 129, 8),
        *range(144, factor + 1, 16),
    }
    return {int(np.ceil(base * k / dt)) + 1: k for k in sorted(lengths) if k <= factor}


def snapshot(updates, count, device):
    (original,) = updates.grid.ntff_monitors
    if original._finalised or not np.all(original.window_values == 1):
        raise ValueError("Need one active rectangular KSIR monitor")
    if original._incident_next_iteration != count or any(
        a._next_iteration != count for a in original._accumulators.values()
    ):
        raise ValueError("Incomplete E, H or illumination at the requested cutoff")
    monitor = copy(original)
    monitor.iterations = count
    monitor._incident_electric = original._incident_electric.copy()
    monitor._accumulators = {}
    for key, a in original._accumulators.items():
        part = copy(a)
        part.iterations = count
        part.inside_dft = a.inside_dft.copy()
        part.outside_dft = a.outside_dft.copy()
        monitor._accumulators[key] = part
    if not device:
        monitor.finalise()
    else:
        collector = copy(updates.ntff_collector.frequency)
        collector.monitors = [monitor]
        collector.records = [replace(r, monitor=monitor) for r in collector.records]
        ((source, incident),) = collector.incident_records
        if source is not original:
            raise ValueError("Mismatched incident observer")
        collector.incident_records = [(monitor, [replace(r, monitor=monitor) for r in incident])]
        collector.finalise()
    if original._finalised or any(a._finalised for a in original._accumulators.values()):
        raise RuntimeError("Premature finalization of the running DFT")
    # The streaming transform has one default angle. The reusable surface
    # writer applies the requested two cuts and the angular quadrature.
    (compiled,) = updates.grid.ntff_output_writers
    writer = copy(compiled)
    if writer.frequency_monitors != {"band": original}:
        raise ValueError("Expected a single band on the measurement surface")
    writer.frequency_monitors = {"band": monitor}
    writer._results, writer._radiation_cache, writer._port_cache = {}, {}, {}
    (request,) = writer.far_requests
    return writer.result_for(request).fields, monitor.result.incident_electric


def observe(folder, mesh, case, method, gpu):
    if gpu is None:
        from gprMax.updates.cpu_updates import CPUUpdates as Backend
    else:
        from gprMax.updates.cuda_updates import CUDAUpdates as Backend
    normal = Backend.observe_ntff_magnetic
    blocks = {}
    wanted = {}

    def record(updates, iteration):
        normal(updates, iteration)
        if not wanted:
            (mon,) = updates.grid.ntff_monitors
            wanted.update(cutoffs(case.record, mon.dt, replace(case, record=1).duration))
            if max(wanted) != mon.iterations:
                raise ValueError("Unexpected number of host steps")
        count = iteration + 1
        if count not in wanted:
            return
        fields, incident = snapshot(updates, count, gpu is not None)
        far = np.stack([fields["Etheta"], fields["Ephi"]], axis=-1)
        rcs = fields["rcs"]
        power = np.linalg.norm(incident, axis=1) ** 2
        if not np.all((power > 0) & (power >= 1e-4 * power.max())):
            raise ArithmeticError("Invalid incident power at cutoff")
        if not all(np.isfinite(v).all() for v in (far, rcs, incident)):
            raise ArithmeticError("Nonfinite NTFF cutoff")
        np.testing.assert_allclose(
            4 * np.pi * np.sum(abs(far) ** 2, axis=2) / power[:, None], rcs, rtol=1e-12, atol=1e-30
        )
        blocks[count] = dict(far=far, rcs=rcs, incident=incident)
        print(method, case.target, count, "steps", wanted[count], "windows", flush=True)

    with patch.object(Backend, "observe_ntff_magnetic", record):
        measure(case, method, folder, mesh, gpu)
    if blocks.keys() != wanted.keys():
        raise ValueError("Missing NTFF cutoff")
    with np.load(folder / "fields.npz", allow_pickle=False) as final:
        for name, value in blocks[max(wanted)].items():
            np.testing.assert_allclose(value, final[name], rtol=1e-12, atol=1e-25)
    path = folder / "prefixes.npz"
    np.savez_compressed(
        path,
        steps=list(wanted),
        factor=list(wanted.values()),
        **{name: np.stack([blocks[i][name] for i in wanted]) for name in blocks[max(wanted)]},
    )
    info = json.loads((folder / "result.json").read_text())
    info["sha256"][path.name] = digest(path)
    write_json(folder / "result.json", info)


def stock(target, factor):
    return Case(band="stock", half=8, pml=6, record=factor, target=target)


def design(factor, coarse_pml=None):
    """Run both illuminations on the coarse grid and axial incidence on the stock grid."""
    for target in ("pec", "ghost"):
        if coarse_pml is None:
            yield stock(target, factor)
        else:
            for direction in ("axial", "face"):
                yield Case(target=target, record=factor, direction=direction, pml=coarse_pml)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("meshes", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--factor", type=int, default=256)
    parser.add_argument(
        "--coarse-pml",
        type=int,
        choices=(8, 12),
        help="Use the coarse cases and this PML thickness",
    )
    parser.add_argument("--direction", choices=("axial", "face"), help="Run just this illumination")
    parser.add_argument("--single", nargs=2, metavar=("TARGET", "METHOD"))
    args = parser.parse_args()
    root, meshes = args.output.resolve(), args.meshes.resolve()
    if args.factor < 2:
        raise ValueError("Use at least two observation windows")
    cases = list(design(args.factor, args.coarse_pml))
    if args.direction:
        cases = [case for case in cases if case.direction == args.direction]
        if not cases:
            parser.error("The stock design uses axial illumination")
    if args.single:
        target, method = args.single
        if target not in ("ghost", "pec") or method not in (*INTERFACE_MATCHING, "yee"):
            raise ValueError(args.single)
        (case,) = [
            c for c in cases if c.target == target and c.direction == (args.direction or "axial")
        ]
        mesh = meshes / f"{case.band}-{target}-standard-h{case.half}.npz"
        if not mesh.is_file():
            raise FileNotFoundError(mesh)
        observe(root, mesh, case, method, args.gpu)
        return 0
    jobs = {}
    for case in cases:
        case.validate()
        for method in ("none", "three-row"):
            key = label(case) + "-" + method
            cmd = [
                sys.executable,
                "-m",
                "testing.dgtd.interface_matching.window_sweep",
                str(root / key),
                str(meshes),
                "--factor",
                str(args.factor),
                "--single",
                case.target,
                method,
            ]
            if args.coarse_pml is not None:
                cmd.extend(["--coarse-pml", str(case.pml), "--direction", case.direction])
            if args.gpu is not None:
                cmd.extend(["--gpu", str(args.gpu)])
            jobs[key] = dict(group="windows", case=asdict(case), method=method, command=cmd)
    return run(
        root,
        jobs,
        [
            Path(__file__),
            *(
                REPO / "gprMax/ntff" / f"{n}.py"
                for n in ("frequency_domain", "device", "interface")
            ),
        ],
    )


if __name__ == "__main__":
    sys.exit(main())
