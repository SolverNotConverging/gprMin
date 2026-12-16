"""Compare the causal and periodic strips on the small terminated systems of direct.py."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from . import modal, strip, transient
from .planar_report import table

# Import after modal so the original planar study can resolve its own modules.
from testing.dgtd.planar_interface.verify import finite, finite_admittance


def explicit_steps(wave, rows, alpha, n, bulk, lift, count):
    """Apply the mass-normalized finite Maxwell map to a unit slow impulse.

    Keep all magnetic and electric unknowns, including the normal H and
    tangential E at the boundary. This evaluation has no time convolution
    or harmonic expansion. See the matrix F in the archived direct.py.
    """
    size = bulk.shape[0]
    c, m, r, _ = rows[0]
    f = np.zeros((size + 3, size + 2), complex)
    f[:2, :2] = -np.eye(2) / np.sqrt(c * m)
    f[2, 1] = -1j * wave.q * np.sqrt(r / c)
    f[3:, :2] = lift / np.sqrt(c)
    f[3:, 2:] = bulk.toarray()
    f = csr_matrix(f)
    adj = f.getH().tocsr()
    h = wave.t / n
    j = np.eye(f.shape[0], 2) / np.sqrt(m)
    kick = j - alpha * (f @ (adj @ j))
    magnetic = kick.copy()
    electric = np.zeros((size + 2, 2), complex)
    readout = np.zeros((count // n, 2, 2), complex)
    drive = np.zeros((count, 2, 2), complex)
    for i in range(count):
        if i % n == 0:
            readout[i // n] = kick.conj().T @ magnetic
        drive[i] = electric[:2] / np.sqrt(c)
        magnetic += (h / 2) * (f @ electric)
        electric -= h * (adj @ magnetic)
        magnetic += (h / 2) * (f @ electric)
    # The instantaneous term is included in the trace used for radiation.
    drive[0] += alpha / (m * c * h) * np.eye(2)
    return readout, drive


def check(row, periods=8):
    p = int(row.p)
    depth = 3 - p
    n, alpha = int(row.substeps), float(row.alpha)
    rows = modal.REFERENCE if row.method == "revised" else modal.WHITNEY[:1]
    if len(rows) != row.rows:
        raise ValueError("Unexpected spatial profile")
    wave = modal.Wave(
        dict(
            dg_order=p,
            fine_cubes_per_host=1,
            host_cpw=6,
            theta_deg=42,
            phi_deg=0,
            host_courant_factor=1,
        )
    )
    bulk, lift = finite(p, wave.ky, depth)
    h = wave.t / n
    count = periods * n
    read, drive = explicit_steps(wave, rows, alpha, n, bulk, lift, count)
    blocks = transient.stack(wave, *transient.projection(wave, 0, 0))
    kernel = transient.impulse(blocks, h, depth, count)
    measured, samples = transient.advance_port(kernel, rows, n, h, alpha, wave.q)
    radiation = finite_admittance(bulk, lift, wave.poles(n)[0])
    gram = lift.conj().T @ lift
    target, harmonic = modal.response(wave, rows, alpha, radiation, gram)
    port, field = strip.fine_period(wave, rows, alpha, radiation, gram)
    returned, spectrum, _, _ = strip.measure(wave, rows, port, field)
    return dict(
        method=row.method,
        p=p,
        depth=depth,
        n=n,
        h=h,
        alpha=alpha,
        periods=periods,
        archived_reflection_error=row.reflection_error,
        max_readout_error=abs(read - measured).max(),
        max_trace_error=abs(drive - samples).max(),
        max_R_error=abs(returned - target).max(),
        max_spectrum_error=abs(spectrum - harmonic).max(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    data = table(modal.FROZEN / "direct.csv")
    chosen = data[data.method.isin(("baseline", "revised"))]
    results = pd.DataFrame([check(row) for row in chosen.itertuples()])
    worst = results.filter(like="error").max()
    print(results.to_string(index=False))
    if (
        len(results) != 8
        or not np.isfinite(results.select_dtypes("number")).all().all()
        or worst.max() > 1e-9
    ):
        raise ArithmeticError("Terminated strip failed to reproduce the explicit coupling map")
    args.dest.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.dest / "direct_check.csv", index=False)


if __name__ == "__main__":
    main()
