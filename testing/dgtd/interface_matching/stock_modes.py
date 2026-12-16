"""Test whether the stock PEC sphere's folded response is concentrated in fast modes.

These are modes of the lossless DG and shared-edge block with no host impulse.
The full exterior and its PML are absent. Reuse the measured q=-1 electric
field from the original matched run as a common starting direction.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh_tridiagonal

from .factorial import control, make_case
from .scatter_batch import label
from .sphere_bounds import rebuild
from .stock_balance import FastElectric, separate
from .stock_clock import PROBES
from .stock_fine import TONE
from .sweep import digest


def folded(values, n, dt):
    """Verlet frequency, reflected once about the host sample rate."""
    if not np.all((values > 0) & (values < 4 * n * n)):
        raise ArithmeticError("Unstable isolated frequency")
    return (1 - n / np.pi * np.arcsin(np.sqrt(values) / (2 * n))) / dt


def ritz(action, basis, diag, off):
    """Refine the two largest distinct starting overlaps in the observed band.

    The last subdiagonal multiplies the component lost on truncation. Retain
    it when minimizing each residual within the near-resonant Ritz subspace.
    Always orthogonalize and check the resulting full vectors with the
    original operator, independent of projected estimates or lost orthogonality.
    """
    values, u = eigh_tridiagonal(diag, off[:-1], select="v", select_range=(36, 39))
    candidates = []
    for i in np.argsort(-(u[0] ** 2)):
        target = values[i]
        if any(abs(target - v) < 1e-3 for v, _ in candidates):
            continue
        for _ in range(4):
            matrix = np.vstack((np.diag(values - target), off[-1] * u[-1]))
            coeff = np.linalg.svd(matrix, full_matrices=False)[2][-1]
            target = values @ (coeff**2)
        if not any(abs(target - v) < 1e-3 for v, _ in candidates):
            candidates.append((target, u @ coeff))
        if len(candidates) == 2:
            break
    if len(candidates) != 2:
        raise ArithmeticError("Missing distinct modes")
    vectors = np.stack([col for _, col in candidates]) @ basis
    q, r = np.linalg.qr(vectors.T)
    if np.min(abs(np.diag(r))) < 1e-4:
        raise ArithmeticError("Nearly dependent fast modes")
    aq = np.column_stack([action(v) for v in q.T])
    projected = q.T @ aq
    np.testing.assert_allclose(projected, projected.T, rtol=0, atol=5e-12)
    lam, rotation = np.linalg.eigh(projected)
    modes = (q @ rotation).T
    residuals = np.linalg.norm(np.stack([action(v) for v in modes]) - lam[:, None] * modes, axis=1)
    return lam, modes, residuals


def solve(action, seed, lengths):
    """Symmetric Lanczos using the dominant real phase of the measured vector."""
    start = (seed * np.exp(-0.5j * np.angle(np.dot(seed, seed)))).real
    m = max(lengths)
    basis = np.empty((m, len(start)))
    a, b = np.empty(m), np.empty(m)
    basis[0] = start / np.linalg.norm(start)
    for j in range(m):
        z = action(basis[j])
        if j:
            z -= b[j - 1] * basis[j - 1]
        a[j] = basis[j] @ z
        z -= a[j] * basis[j]
        b[j] = np.linalg.norm(z)
        if j + 1 in lengths:
            yield (j + 1, *ritz(action, basis[: j + 1], a[: j + 1], b[: j + 1]))
        if j + 1 < m:
            if not b[j] > 0:
                raise ArithmeticError("Lanczos breakdown")
            basis[j + 1] = z / b[j]


def sample(path, operator, measurement):
    if digest(path / "fine.npz") != measurement["sha256"]["fine.npz"]:
        raise ValueError("Changed DG phase samples")
    with np.load(path / "fine.npz") as d:
        np.testing.assert_array_equal(d["edge_ids"], operator.link.edge_ids)
        np.testing.assert_array_equal(
            [d["dt"], d["n"], d["tone"]], [operator.dt, measurement["n"], TONE]
        )
        np.testing.assert_array_equal(
            d["q"], np.rint(np.fft.fftfreq(measurement["n"]) * measurement["n"])
        )
        return np.hstack((d["electric"].reshape(measurement["n"], -1), d["edge"]))


def setup(root, work, name, dg, compute):
    case = make_case("pec", "axial", 90, 2, 8)
    source = root / ("stock-fine" if dg == 0.75 else f"stock-fine-{dg}")
    key = label(case) + "-" + name
    manifest = json.loads((source / "manifest.json").read_text())
    if (
        manifest["status"] != "complete"
        or manifest["failed"]
        or manifest["jobs"][key]["control"] != name
    ):
        raise ValueError("Incomplete or incorrect stock profiles")
    info = manifest["completed"][key]
    initial = root / "stock-fine"
    seed_key = label(case) + "-three-row"
    reference = json.loads((initial / "manifest.json").read_text())["completed"][seed_key]
    for k in ("case", "mesh", "mesh_file_sha256", "dt", "steps"):
        if info[k] != reference[k]:
            raise ValueError("Changed input " + k)

    def evaluate(grid, geometry):
        op = FastElectric(grid, geometry)
        op.check()
        seed = op.weighted(sample(initial / seed_key, op, reference)[-1])
        measured = sample(source / key, op, info)
        compute(op, info["n"], seed / np.linalg.norm(seed), measured)
        return {}

    with control(name) as method:
        rebuild(work, source, manifest, case, method, evaluate, name=name, dg_courant=dg)


def extract(root, work, name, dg, length):
    work.mkdir(parents=True, exist_ok=False)

    def compute(op, n, seed, x):
        rows = []
        for m, lam, modes, residual in solve(op.symmetric, seed, [length // 2, length]):
            freq = folded(lam, n, op.dt)
            print("Lanczos", m, "frequencies", freq, "residuals", residual, flush=True)
            for j in range(2):
                rows.append(
                    dict(
                        control=name,
                        dg_courant=dg,
                        n=n,
                        steps=m,
                        mode=j,
                        eigenvalue=lam[j],
                        folded_hz=freq[j],
                        residual=residual[j],
                        start_share=abs(modes[j] @ seed) ** 2,
                    )
                )
        table = pd.DataFrame(rows)
        table.to_csv(work / "iterations.csv", index=False)
        if np.max(residual) > 5e-5 or not np.isfinite(table.select_dtypes("number")).all().all():
            raise ArithmeticError("Inaccurate fast eigenpair")
        np.savez_compressed(work / "modes.npz", mode=modes, eigenvalue=lam)

    setup(root, work, name, dg, compute)


def project(op, n, x, lam, vectors):
    """Validate the full eigenvectors and project the measured second differences."""
    np.testing.assert_allclose(vectors @ vectors.T, np.eye(2), atol=2e-12, rtol=0)
    kv = np.stack([op.symmetric(v) for v in vectors])
    error = np.linalg.norm(kv - lam[:, None] * vectors, axis=1)
    if error.max() > 5e-5:
        raise ArithmeticError("Mode check failed on the original operator")
    freq = folded(lam, n, op.dt)
    kx = np.stack([op.apply(v) for v in x])
    d, _, kick, window, _ = separate(x, kx, TONE * op.dt)
    raw = op.recover_drive(kick)
    data, unfiltered, filtered, seam = map(op.weighted, (x[-1], raw, kick, window))
    volume = vectors[:, : op.volume_dofs].reshape(2, *op.shape)
    gain = 1 - op.alpha * lam
    energy = np.linalg.norm(data) ** 2
    drive = vectors @ unfiltered
    impulse = vectors @ filtered
    observed = vectors @ data
    f_err = abs(impulse - gain * drive) / np.linalg.norm(unfiltered)
    rhs = impulse + vectors @ seam
    mismatch = abs((lam - d[-1]) * observed - rhs) / np.sqrt(energy)
    if np.any(f_err > op.alpha * error + 2e-12) or np.any(mismatch > error + 2e-10):
        raise ArithmeticError("Inconsistent modal exchange")
    weights = (volume**2).sum(axis=(2, 3))
    table = pd.DataFrame(
        dict(
            mode=[0, 1],
            n=n,
            host_dt=op.dt,
            eigenvalue=lam,
            folded_hz=freq,
            fast_hz=1 / op.dt - freq,
            residual=error,
            field_share=abs(observed) ** 2 / energy,
            edge_share=1 - weights.sum(axis=1),
            probe_share=weights[:, PROBES].sum(axis=1) / weights.sum(axis=1),
            peak_element=np.argmax(weights, axis=1),
            alpha=op.alpha,
            transfer=gain,
            filter_projection_error=f_err,
            equation_error=mismatch,
        )
    )
    for key, value in (
        ("field", observed),
        ("unfiltered", drive),
        ("kick", impulse),
        ("window", vectors @ seam),
    ):
        table[key + "_re"] = value.real
        table[key + "_im"] = value.imag
    return table


def report(root, bank, work, dest):
    work.mkdir(parents=True, exist_ok=False)
    checked, history, archive = [], [], {}
    for control_name, dg in [
        ("combined", 0.75),
        ("spatial", 0.75),
        *(("three-row", v) for v in (0.75, 0.64, 0.54, 0.36)),
    ]:
        key = ("combined" if control_name == "spatial" else control_name) + f"-{dg}"
        folder = bank / key
        with np.load(folder / "modes.npz") as f:
            lam, vectors = f["eigenvalue"], f["mode"]
        if control_name != "spatial":
            data = pd.read_csv(folder / "iterations.csv")
            if set(data.control) != {control_name} or set(data.dg_courant) != {dg}:
                raise ValueError("Wrong mode inputs")
            np.testing.assert_allclose(
                data.loc[data.steps == data.steps.max(), "eigenvalue"], lam, rtol=1e-14
            )
            history.append(data)
            archive[key] = vectors

        def compute(op, n, seed, x):
            table = project(op, n, x, lam, vectors)
            table["seed_share"] = abs(vectors @ seed) ** 2
            checked.append(table.assign(control=control_name, dg_courant=dg))
            print(control_name, dg, "field share", table.field_share.sum(), flush=True)

        setup(root, work, control_name, dg, compute)
    results = pd.concat(checked, ignore_index=True)
    if len(results) != 12 or not np.isfinite(results.select_dtypes("number")).all().all():
        raise ArithmeticError("Invalid fast-mode comparison")
    dest.mkdir(parents=True, exist_ok=True)
    results.to_csv(dest / "stock_modes.csv", index=False)
    pd.concat(history).to_csv(dest / "stock_modes_iterations.csv", index=False)
    np.savez_compressed(dest / "stock_modes.npz", **archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--iterations", type=int, default=12288)
    parser.add_argument("--dg-courant", type=float, choices=[0.75, 0.64, 0.54, 0.36], default=0.75)
    parser.add_argument("--control", choices=["three-row", "combined"], default="three-row")
    parser.add_argument("--report", nargs=2, type=Path, metavar=("WORK", "DEST"))
    args = parser.parse_args()
    if args.report:
        report(args.root, args.bank, *args.report)
    else:
        if args.control == "combined" and args.dg_courant != 0.75:
            parser.error("The fixed-row controls use the original fine step")
        extract(
            args.root,
            args.bank / f"{args.control}-{args.dg_courant}",
            args.control,
            args.dg_courant,
            args.iterations,
        )
