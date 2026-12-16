"""Optional double-precision sparse CPU path for the finite DG impulse study.

Use the same arguments as transient, without --gpu. This path needs Cython
3, a C compiler and a writable DGTD_CYTHON_CACHE. Pass OpenMP compiler and
linker flags in CFLAGS and LDFLAGS to use several cores.
"""

from functools import cache
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import transient
from .sweep import REPO, digest, write_json


@cache
def load_operator():
    import pyximport

    directory = os.getenv("DGTD_CYTHON_CACHE")
    if not directory:
        raise ValueError("Set DGTD_CYTHON_CACHE to an isolated build directory")
    pyximport.install(language_level=3, build_dir=directory)
    from ._chain import Curl

    return Curl


def impulse(blocks, h, depth, steps, xp=np, progress=None):
    """Reuse the exact nonzero coefficients. Only the interior products are sparse."""
    if xp is not np:
        raise ValueError("Use transient for CUDA")
    base, ahead, face, drive = blocks
    n, a = len(base), len(drive)
    op = load_operator()(h * base, h * ahead, depth)
    field = np.zeros((n, depth + 2, 2), complex)
    magnetic = field.copy()
    magnetic[:a, 1] = h * drive
    e, m = (v.view(float).ravel() for v in (field, magnetic))
    response = np.empty((steps, 2, 2), complex)
    pickup = drive.conj().T
    boundary = h * face
    for i in range(steps):
        response[i] = pickup @ magnetic[:a, 1]
        # The skew boundary term has the same sign in both staggered shears.
        op.apply(e, m, -1.0)
        field[:a, 1] += boundary @ magnetic[:a, 1]
        op.apply(m, e, 1.0)
        magnetic[:a, 1] += boundary @ field[:a, 1]
        if progress and ((i + 1) % 1200 == 0 or i + 1 == steps):
            progress(i + 1, response[i])
    return response


def sources():
    files = [Path(__file__), Path(__file__).with_name("_chain.pyx")]
    return {str(f.resolve().relative_to(REPO)): digest(f) for f in files}


def main():
    from importlib.metadata import version

    metadata = dict(
        backend="numpy-sparse",
        sources=sources(),
        cython=version("Cython"),
        threads=os.getenv("OMP_NUM_THREADS"),
        compiler_flags=os.getenv("CFLAGS"),
        linker_flags=os.getenv("LDFLAGS"),
        dense_checks=[],
    )

    dense = transient.impulse

    def checked(blocks, h, depth, steps, xp, progress):
        # Same phase, excitation and clock on a short stack. Test the open
        # termination as well as the signs at the driven end of the chain.
        actual = impulse(blocks, h, 16, 1200, xp)
        target = dense(blocks, h, 16, 1200)
        difference = actual - target
        relative = np.linalg.norm(difference) / np.linalg.norm(target)
        peak = abs(difference).max()
        if not (relative < 1e-12 and peak < 1e-12):
            raise ArithmeticError("Dense and sparse CPU impulse sweeps disagree")
        metadata["dense_checks"].append(dict(depth=16, steps=1200, relative=relative, peak=peak))
        return impulse(blocks, h, depth, steps, xp, progress)

    def stamp(path, record):
        write_json(path, {**record, **metadata})

    # Keep the dense driver and its validation protocol frozen across runs.
    with patch.object(transient, "impulse", checked), patch.object(transient, "write_json", stamp):
        transient.main()


if __name__ == "__main__":
    main()
