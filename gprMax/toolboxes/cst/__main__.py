"""Run DGTD on a saved CST project. Results go in a folder named after
the project. For example, antenna.cst uses antenna/Result for CST data
and antenna/DGTD for solver files. DGTD uses its own mesh,
time window and stopping criteria. Existing results are never replaced.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from gprMax import DGTDMesh

from .project import excitation_plan, read_project
from .runner import run_project
from .scene import (
    DEFAULT_DFT_TOLERANCE,
    DEFAULT_ENERGY_DB,
    DEFAULT_MESH,
    DEFAULT_PML_DB,
    _pml_settings,
    _resolve_transient,
)
from .terminals import feed_report


def _mesh_preset(value):
    try:
        return DGTDMesh(preset=value).preset
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("project", type=Path, help="Path to your existing .cst file")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--inspect", action="store_true", help="Print the model and DGTD settings without running"
    )
    action.add_argument(
        "--output", type=Path, help="Write a separate project at an unused .cst path"
    )
    parser.add_argument(
        "--modes-only",
        action="store_true",
        help="Mesh and solve the port cross sections",
    )
    parser.add_argument("--gpu", type=int, help="CUDA device index (default CPU)")
    parser.add_argument(
        "--mesh",
        type=_mesh_preset,
        metavar="PRESET",
        default=DEFAULT_MESH,
        help=f"DGTD mesh preset (default %(default)s). Choose from {', '.join(DGTDMesh.presets)}.",
    )
    parser.add_argument(
        "--refinements",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="Maximum local refinement passes, with diagnostics (default 0)",
    )
    parser.add_argument(
        "--pml-db",
        type=float,
        default=DEFAULT_PML_DB,
        help="Normal-incidence PML reflection target in dB (default %(default)s)",
    )
    parser.add_argument(
        "--duration-ns",
        type=float,
        help="Override the longer of 20 pulse widths and 10 domain round trips",
    )
    parser.add_argument("--no-convergence", action="store_true", help="Use the full time window")
    parser.add_argument(
        "--energy-db",
        type=float,
        help=f"Residual energy in dB (default {DEFAULT_ENERGY_DB})",
    )
    parser.add_argument(
        "--dft-tolerance",
        type=float,
        help=f"Relative complex DFT change (default {DEFAULT_DFT_TOLERANCE})",
    )
    args = parser.parse_args(argv)
    if args.modes_only and args.refinements:
        parser.error("Automatic mesh refinement requires a transient solve")
    if args.no_convergence and (args.energy_db is not None or args.dft_tolerance is not None):
        parser.error("Convergence thresholds cannot be used with --no-convergence")
    time_options = dict(
        duration=None if args.duration_ns is None else args.duration_ns * 1e-9,
        energy_db=DEFAULT_ENERGY_DB if args.energy_db is None else args.energy_db,
        dft_tolerance=DEFAULT_DFT_TOLERANCE if args.dft_tolerance is None else args.dft_tolerance,
    )
    if args.no_convergence:
        time_options["energy_db"] = None
    if args.inspect:
        model = read_project(args.project)
        duration, stopping, limits = _resolve_transient(model, **time_options)
        width, sigma = _pml_settings(model, args.pml_db)
        fields = asdict(model)
        for key in ("settings", "combinations", "excitations"):
            del fields[key]
        if args.modes_only and not model.ports:
            parser.error("Modes preview requires a waveguide port")
        fields["excitation_plan"] = excitation_plan(model)
        fields["sweep_points"] = model.sweep_points
        fields["time_limit_s"] = duration
        fields["automatic_limits"] = limits
        fields["dgtd"] = dict(
            field_order=2,
            mesh=args.mesh,
            refinements=args.refinements,
            pml_db=args.pml_db,
            pml_m=width,
            pml_sigma_max_s_per_m=sigma,
            convergence=asdict(stopping) if stopping and not args.modes_only else None,
        )
        fields["feeds"] = feed_report(model)
        print(json.dumps(fields, indent=2))
        return
    output = run_project(
        args.project,
        args.output,
        gpu=args.gpu,
        modes_only=args.modes_only,
        mesh=args.mesh,
        pml_db=args.pml_db,
        refinements=args.refinements,
        **time_options,
    )
    print(f"DGTD files in {output.with_suffix('') / 'DGTD'}")
    print(f"Open {output} in CST.")


if __name__ == "__main__":
    main()
