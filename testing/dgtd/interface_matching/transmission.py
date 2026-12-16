"""Physical transmitted E at the interface, distinct from the imposed trace."""

import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve

from gprMax.dgtd.reference import ReferenceTet
from . import bloch_check, modal
from .planar_report import PLANAR, table
from .sweep import digest


def principal(wave, n):
    """Return physical mode maps in a phase convention independent of eigenvector scaling.

    In the two helicity problems the electric field is half the sum
    of E+iZH and E-iZH. For each branch project its volume field onto
    a unit-amplitude plane wave at x=0 in the same mass metric. Multiplying
    by the corresponding left-mode coefficient cancels arbitrary phase.
    """
    phase, trace = bloch_check.projection(wave, 0, 0)
    base, cy, cz, faces, j, *_ = modal.oblique.unit_cell(wave.p)
    curl = base.astype(complex)
    for k, block in zip(phase, (cy, cz)):
        curl += np.exp(1j * k) * block + np.exp(-1j * k) * block.T
    z = wave.poles(n)[0][0] / wave.r
    plus, positive = bloch_check.pencil(curl, faces, j, z, modes=True)
    minus, negative = bloch_check.pencil(curl, faces, j, -z, modes=True)
    eye = np.eye(len(j))
    vp, vm = np.split(
        solve(np.block([[eye, minus], [plus, eye]]), 2 * np.vstack((trace, trace))), 2
    )
    ref = ReferenceTet(wave.p)
    tet = np.array(
        [
            np.vstack((np.zeros(3), np.eye(3)[list(order)].cumsum(0)))
            for order in permutations(range(3))
        ]
    )
    xyz = ref.nodes @ tet
    root = np.linalg.cholesky(ref.mass)
    projection = np.zeros((2, 2), complex)
    flux_map = np.zeros((2, 2), complex)
    q = np.linalg.norm(phase)
    transverse = phase / q if q else np.array([1.0, 0.0])
    normals = []
    for sign, branches, load, v in ((1, positive, plus, vp), (-1, negative, minus, vm)):
        for value, psi, dual, flux in branches:
            k = np.r_[np.angle(value), phase]
            if bloch_check.overlap(wave.p, k, psi, sign) <= 0.95:
                continue
            amp = dual @ np.vstack((load @ v, v))
            sample = (np.exp(1j * (xyz @ k)) @ root).ravel()
            electric = 0.5 * (sample.conj() @ psi.reshape(-1, 3)) / np.vdot(sample, sample)
            # TM has positive tangential component along the phase direction.
            tm = np.r_[-q, k[0] * transverse] / np.linalg.norm(k)
            te = np.r_[0.0, -transverse[1], transverse[0]]
            projection += np.outer(np.stack([tm, te]) @ electric, amp)
            flux_map += sign * flux * np.outer(amp.conj(), amp)
            normals.append(k[0] * wave.r)
    if len(normals) not in (0, 2):
        raise ValueError("Unresolved helicity pair")
    return projection, flux_map, np.mean(normals) if normals else None


def analyze(case, raw, reference):
    wave = modal.Wave(case)
    (n,) = reference.n.unique()
    electric, flux, kx = principal(wave, n)
    if not (reference.propagates == (kx is not None)).all():
        raise ArithmeticError("Cutoff disagreement with the independent flux table")
    if kx is not None:
        np.testing.assert_allclose(reference.kx, kx, rtol=1e-10)
    scale = np.cos(wave.w * wave.t / (2 * n)) / np.cos(wave.w * wave.t / 2) / wave.target
    for row in reference.itertuples():
        drive = raw[f"half-space_{row.model}_spectrum"][0]
        other = raw[f"periodic strip_{row.model}_spectrum"][0]
        j = int(row.pol == "TE")
        p = (drive[:, j].conj() @ flux @ drive[:, j]).real * scale[j]
        np.testing.assert_allclose(p, row.P_main, atol=2e-12, rtol=2e-10)
        data = dict(
            case_id=row.case_id,
            model=row.model,
            pol=row.pol,
            propagates=row.propagates,
            P_main=p,
            drive_phase_deg=np.angle(drive[j, j], deg=True),
        )
        if row.propagates:
            co, cross = (electric @ drive[:, j])[[j, 1 - j]]
            measured = electric @ other[:, j]
            np.testing.assert_allclose([co, cross], measured[[j, 1 - j]], atol=1e-10, rtol=0)
            if abs(co) < 1e-6:
                raise ArithmeticError("Unresolved principal electric phase")
            # This field projection is close to a plane wave, but the exact
            # transmitted power uses the discrete modal flux matrix above.
            cosine = kx / np.linalg.norm([kx, wave.ky, wave.kz])
            plane_power = (abs(co) ** 2 + abs(cross) ** 2) * cosine * scale[j]
            data.update(
                T_co_re=co.real,
                T_co_im=co.imag,
                T_cross_re=cross.real,
                T_cross_im=cross.imag,
                transmitted_phase_deg=np.angle(co, deg=True),
                drive_offset_deg=np.angle(co / drive[j, j], deg=True),
                strip_error=float(abs(measured - electric @ drive[:, j]).max()),
                plane_power_error=plane_power - p,
            )
        yield data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    folder = args.root / "fundamental"
    info = json.loads((folder / "manifest.json").read_text())
    rows = []
    for group in PLANAR:
        batch = args.root / group
        results = json.loads((batch / "manifest.json").read_text())
        for key, case in results["jobs"].items():
            file = batch / f"{key}.npz"
            ref = folder / f"{key}.csv"
            if (
                digest(file) != results["completed"][key]["raw_sha256"]
                or digest(ref) != info["completed"][key]["csv_sha256"]
            ):
                raise ValueError("Changed input for " + key)
            with np.load(file, allow_pickle=False) as raw:
                rows.extend(analyze(case, raw, table(ref)))
        print(group, len(rows), flush=True)
    frame = pd.DataFrame(rows).sort_values(["case_id", "model", "pol"])
    if (
        len(frame) != 2108
        or frame.duplicated(["case_id", "model", "pol"]).any()
        or not np.isfinite(frame[frame.propagates].select_dtypes("number")).all().all()
    ):
        raise ValueError("Invalid transmission table")
    frame.to_csv(
        args.dest / "transmission.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print(
        frame[frame.case_id == "Y005"][
            ["model", "pol", "transmitted_phase_deg", "drive_offset_deg"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
