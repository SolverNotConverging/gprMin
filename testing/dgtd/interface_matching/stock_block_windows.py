"""Extend the stock n=18 mode-blocking experiment over successive DFT windows."""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
from unittest.mock import patch

from . import scattering, stock_isolation, window_sweep
from .scatter_batch import run
from .sweep import digest


def windows(case, method, root, mesh, gpu, *, dg_courant):
    if dg_courant != 0.75 or method != "three-row" or gpu is not None:
        raise ValueError("Expected the stock CPU profile")
    # The window observer retains the original measure callable, using
    # the stock solver factor 0.75. The outer wrapper installs the projector.
    window_sweep.observe(root, mesh, case, method, gpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--factor", type=int, choices=(8, 32, 64, 128), default=128)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    out, root = args.output.resolve(), args.root.resolve()
    mesh = root / "spheres/meshes/stock-pec-standard-h8.npz"
    modes = root / "operators/modes/three-row-0.75/modes.npz"
    if not mesh.is_file() or not modes.is_file():
        raise FileNotFoundError("Missing stock operator inputs")
    if args.single:
        with patch.object(scattering, "measure", windows):
            stock_isolation.measure(out, mesh, modes, 0.75, "both", args.factor)
        return 0

    case = window_sweep.stock("pec", args.factor)
    command = [
        sys.executable,
        "-m",
        "testing.dgtd.interface_matching.stock_block_windows",
        str(out / "both"),
        str(root),
        "--factor",
        str(args.factor),
        "--single",
    ]
    job = dict(
        group="mode-windows",
        case=asdict(case),
        method="isolation-both",
        command=command,
        mode_sha256=digest(modes),
    )
    return run(
        out,
        {"both": job},
        [
            Path(__file__),
            Path(stock_isolation.__file__),
            Path(window_sweep.__file__),
            Path(stock_isolation.stock_balance.__file__),
        ],
    )


if __name__ == "__main__":
    sys.exit(main())
