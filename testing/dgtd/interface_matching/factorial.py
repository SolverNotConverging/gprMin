"""Separate storage, exchange and edge assembly on frozen finite sphere meshes.

All alterations to the solver are scoped to one experimental subprocess.
The historical "spatial" control uses the earlier frozen joint weights.
The public "spatial-only" profile has a separate full-Courant calibration.
"""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from gprMax.dgtd import coupling, yee_storage
from gprMax.dgtd.matching import REFERENCE, WHITNEY
from .scatter_batch import label, run
from .scattering import Case, VECTORS, measure

# control name -> (frozen rows or None for the clock rule, exchange scale, assembly)
CONTROLS = {
    "none": (WHITNEY, 1, "dual"),
    "sham": (WHITNEY, 1, "dual"),
    "temporal": (WHITNEY, 1 / 16, "dual"),
    "spatial": (REFERENCE, 1, "dual"),
    "combined": (REFERENCE, 1 / 16, "dual"),
    "three-row": (None, 1 / 16, "dual"),
    "tensor": (None, 1 / 16, "tensor"),
    "interior": (None, 1 / 16, "interior"),
}


@contextmanager
def control(name):
    """Use the same bound and cap machinery, including for the null (sham) test."""
    rows, scale, assembly = CONTROLS[name]
    with ExitStack() as stack:
        if rows is not None and name != "none":
            # The initial magnetic masses and the final electric masses must
            # use the same spatial profile, also for the pure time change.
            stack.enter_context(patch.object(yee_storage, "REFERENCE", rows))
            stack.enter_context(patch.object(yee_storage, "clock_rows", return_value=rows))
            stack.enter_context(patch.object(yee_storage, "EXCHANGE_SCALE", scale))
        if assembly != "dual":
            factory = partial(yee_storage.YeeStorage, assembly=assembly)
            stack.enter_context(patch.object(coupling, "YeeStorage", factory))
        yield "none" if name == "none" else "three-row"


def make_case(target, direction, psi, order, stock_record):
    extra = {}
    if stock_record:
        if stock_record < 1 or direction != "axial" or psi != 90:
            raise ValueError("Expected a positive axial stock record with psi = 90°")
        extra = dict(band="stock", record=stock_record, half=8, pml=6)
    return Case(target=target, direction=direction, psi=psi, order=order, **extra)


def jobs_for(root, meshes, gpu, order, directions, variants, stock_record=0):
    jobs = {}
    for direction in directions:
        for psi in (90,) if stock_record else (90, 0):
            for target in ("ghost", "pec"):
                case = make_case(target, direction, psi, order, stock_record)
                case.validate()
                mesh = meshes / f"{case.band}-{target}-standard-h{case.half}.npz"
                if not mesh.is_file():
                    raise FileNotFoundError(mesh)
                for name in dict.fromkeys(["none", "three-row", *variants]):
                    key = label(case) + "-" + name
                    cmd = [
                        sys.executable,
                        "-m",
                        "testing.dgtd.interface_matching.factorial",
                        str(root / key),
                        str(mesh),
                        "--single",
                        name,
                        target,
                        direction,
                        str(psi),
                        "--order",
                        str(order),
                    ]
                    if gpu is not None:
                        cmd.extend(["--gpu", str(gpu)])
                    if stock_record:
                        cmd.extend(["--stock-record", str(stock_record)])
                    jobs[key] = dict(
                        group="factorial",
                        case=asdict(case),
                        control=name,
                        method="none" if name == "none" else "three-row",
                        command=cmd,
                    )
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("meshes", type=Path)
    parser.add_argument("--order", type=int, choices=(2, 3), default=2)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--directions", nargs="+", choices=list(VECTORS))
    parser.add_argument(
        "--stock-record",
        type=int,
        default=0,
        help="Use the stock axial case with this multiple of its 1.6 ns window",
    )
    parser.add_argument("--variants", nargs="*", choices=list(CONTROLS), default=list(CONTROLS))
    parser.add_argument("--single", nargs=4, metavar=("NAME", "TARGET", "DIRECTION", "PSI"))
    args = parser.parse_args()
    root, meshes = args.output.resolve(), args.meshes.resolve()
    if args.single:
        name, target, direction, psi = args.single
        if not meshes.is_file():
            raise FileNotFoundError(meshes)
        case = make_case(target, direction, int(psi), args.order, args.stock_record)
        with control(name) as method:
            measure(case, method, root, meshes, args.gpu)
        return 0
    directions = args.directions or (["axial"] if args.stock_record else list(VECTORS))
    jobs = jobs_for(
        root, meshes, args.gpu, args.order, directions, args.variants, args.stock_record
    )
    return run(root, jobs, [Path(__file__)])


if __name__ == "__main__":
    sys.exit(main())
