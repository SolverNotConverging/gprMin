"""Isolated nested-clock experiment. The public three-row profile stays uniform.

Use only the closed stability benchmark with no internal ports, sources,
impedance, dispersive laws or guide layers. The LTS geometry and runtime
are those of the normal cavity. Evaluate the spatial coupling on a view
of that grid with the experimental masses, and feed the true rounded
LTS block count to the clock iteration. All ownership checks still run.
"""

import argparse
from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from gprMax.dgtd.coupling import YeeCoupling
from gprMax.dgtd.lts import verlet_strides
from testing.dgtd.subgrid_stability.run_dgtd import run
from .sweep import write_json


class CavityCoupling(YeeCoupling):
    def __init__(self, op, grid, eps0):
        if grid.dgtd_region.runtime_children or grid.dgtd.time_integrator != "lts-verlet":
            raise ValueError("The LTS experiment requires a closed, passive DG cavity")
        view = copy(grid)
        view.dgtd = replace(grid.dgtd, time_integrator="verlet", interface_matching="three-row")
        self.max_stride = 1 << (grid.dgtd.lts_levels - 1)
        super().__init__(op, view, eps0)

    def prepare_exchange(self, op, host_dt, *, step_count):
        def block_clock(omega):
            half = step_count(omega) // 2
            stride = verlet_strides(
                op, host_dt / (2 * (half + half % 2)), max_stride=self.max_stride
            )
            span = int(stride.max())
            return 2 * ((half + span - 1) // span) * span

        return super().prepare_exchange(op, host_dt, step_count=block_clock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--host-courant", type=float, default=1.0)
    parser.add_argument("--box-cells", type=int, default=2)
    parser.add_argument("--integrator", choices=["lts-verlet"], default="lts-verlet")
    parser.add_argument("--seed", type=int)
    for flag in ("graded", "pec", "loaded", "match-yee", "probes"):
        parser.add_argument("--" + flag, action="store_true")
    parser.add_argument("--interface-matching", choices=["none", "three-row"], required=True)
    options = vars(parser.parse_args())
    profile = options.pop("interface_matching")
    context = (
        patch("gprMax.dgtd.runtime.YeeCoupling", CavityCoupling)
        if profile == "three-row"
        else nullcontext()
    )
    with context:
        meta = run(**options)
    meta.update(interface_matching=profile, lts_experiment=True)
    if (profile == "three-row") != ("rows" in meta):
        raise ValueError("Wrong LTS assembly")
    write_json(options["output"] / f"dgtd_subgrid_p{options['order']}.json", meta)


if __name__ == "__main__":
    main()
