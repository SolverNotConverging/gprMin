"""Follow the original two stock-sphere mode shapes as the measured peak moves."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .stock_clock import COUNTS, METHODS, PROBES
from .stock_fine import phases, TONE
from .sweep import digest


def fit(matrix, sample, points):
    """Fit the first two tetrahedra and evaluate the other rows without rescaling."""
    if matrix.shape != (5 * points + 96, 2) or sample.shape != (len(matrix),):
        raise ValueError("Inconsistent probe count")
    split, end = 2 * points, 5 * points
    a, _, rank, s = np.linalg.lstsq(matrix[:split], sample[:split], rcond=None)
    if rank != 2 or not s[0] / s[1] < 100:
        raise ArithmeticError("Unresolved pair of modes")
    residual = sample - matrix @ a
    q, _ = np.linalg.qr(matrix[:end])
    projection = np.linalg.norm(q.T @ sample[:end]) ** 2 / np.linalg.norm(sample[:end]) ** 2
    result = dict(condition=s[0] / s[1], local_share=projection)
    for index, c in enumerate(a):
        result[f"coefficient_{index}_re"] = c.real
        result[f"coefficient_{index}_im"] = c.imag
    regions = dict(
        training=slice(split),
        other=slice(split, end),
        random_volume=slice(end, end + 48),
        random_edge=slice(end + 48, None),
    )
    for name, ix in regions.items():
        norm = np.linalg.norm(sample[ix])
        if not norm > 0:
            raise ArithmeticError("Unresolved field")
        result[name + "_norm"] = norm
        result[name + "_relative_error"] = np.linalg.norm(residual[ix]) / norm
    return result, a


def design(data, box, modes):
    """Fixed spatial columns from the public matched 18-step run."""
    det, mass, ids = data["determinant"], data["mass"], data["edge_ids"]
    shape = (2, len(det), len(mass), 3)
    length = len(det) * len(mass) * 3
    if modes.shape != (2, length + len(ids)):
        raise ValueError("Wrong electric basis")
    np.testing.assert_allclose(modes @ modes.T, np.eye(2), atol=1e-12, rtol=0)
    volume = modes[:, :length].reshape(shape)
    tets, edges = data["tets"], data["edges"]
    if set(tets) & set(PROBES):
        raise ValueError("The random samples overlap the local set")
    with h5py.File(box) as f:
        dx3 = np.prod(f.attrs["dx_dy_dz"])
        g = f["dgtd/yee_storage"]
        index = np.searchsorted(g["E_ids"][:], ids)
        np.testing.assert_array_equal(g["E_ids"][:][index], ids)
        edge_mass = dx3 * g["E_mass"][:][index]
    # Omit the common square root of vacuum permittivity, which goes
    # into the fitted coefficients. Retain physical units on the random channels.
    local = volume[:, PROBES].reshape(2, -1)
    physical = np.linalg.inv(np.linalg.cholesky(mass).T) @ volume[:, tets]
    random = (physical[:, :, 0] / np.sqrt(det[tets])[None, :, None]).reshape(2, -1)
    boundary = modes[:, length + edges] / np.sqrt(edge_mass[edges])
    return np.hstack((local, random, boundary)).T


def fields(data, frequency):
    """Directly sample the five local elements and the 96 other channels."""
    dt, n = float(data["dt"]), int(data["n"])
    steps = int(data["steps"])
    np.testing.assert_array_equal(data["probe_elements"], PROBES)
    phase = phases(steps, dt, n, frequency=frequency - 1 / dt).ravel() / n

    def dft(x):
        y = x.reshape(len(phase), -1)
        return phase.real @ y + 1j * (phase.imag @ y)

    local = dft(data["probe_fields"]).reshape(5, -1, 3)
    random = dft(data["history"])
    if frequency == TONE:
        np.testing.assert_allclose(local, data["electric"][-1, PROBES], rtol=1e-8, atol=1e-12)
        truth = np.r_[
            data["electric"][-1, data["tets"], 0].ravel(), data["edge"][-1, data["edges"]]
        ]
        np.testing.assert_allclose(random, truth, rtol=1e-8, atol=1e-12)
    local = np.linalg.cholesky(data["mass"]).T @ local
    local *= np.sqrt(data["determinant"][PROBES])[:, None, None]
    return np.r_[local.ravel(), random]


def record(root, dg, method):
    folder = root / f"stock-fine-{dg}"
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["status"] != "complete" or manifest["failed"]:
        raise ValueError("Missing paired stock record")
    (key,) = [
        k
        for k, v in manifest["completed"].items()
        if v["method"] == method and v["case"]["target"] == "pec"
    ]
    info = manifest["completed"][key]
    path = folder / key
    for filename in ("fine.npz", "run.h5"):
        if digest(path / filename) != info["sha256"][filename]:
            raise ValueError("Changed stock record")
    if info["n"] != COUNTS[dg]["pec"]:
        raise ValueError("Unverified clock")
    return path, info


def report(root, dest):
    times = pd.read_csv(dest / "stock_clock.csv")
    modes_table = pd.read_csv(dest / "stock_modes.csv")
    initial = modes_table[(modes_table.control == "three-row") & (modes_table.n == 18)]
    np.testing.assert_array_equal(initial.peak_element, PROBES[:2])
    with np.load(dest / "stock_modes.npz") as bank:
        modes = bank["three-row-0.75"]
    baseline, before = record(root, 0.75, "three-row")
    with np.load(baseline / "fine.npz") as data:
        matrix = design(data, baseline / "run.h5", modes)
        template = {
            k: data[k]
            for k in ("tets", "edges", "edge_ids", "probe_elements", "mass", "determinant")
        }
        points = 3 * len(template["mass"])
    archive = dict(matrix=matrix, **template)
    rows = []
    for dg in COUNTS:
        (peak,) = times[
            (times.dg_courant == dg) & (times.method == "three-row") & (times.target == "pec")
        ].local_peak_hz
        if not 3.7e9 <= peak <= 5.2e9:
            raise ValueError("Missing local peak")
        for method in METHODS:
            path, info = record(root, dg, method)
            for key in ("mesh", "mesh_file_sha256", "steps", "dt"):
                if before[key] != info[key]:
                    raise ValueError(f"Changed {key}")
            n = info["n"]
            with np.load(path / "fine.npz") as data:
                for key, values in template.items():
                    np.testing.assert_array_equal(data[key], values)
                for label, freq in (("original", TONE), ("peak", peak)):
                    y = fields(data, freq)
                    row, coeff = fit(matrix, y, points)
                    key = f"{n}_{method}_{label}"
                    archive[key + "_measured"] = y
                    archive[key + "_predicted"] = matrix @ coeff
                    rows.append(
                        dict(
                            n=n,
                            dg_courant=dg,
                            method=method,
                            selection=label,
                            frequency_hz=freq,
                            **row,
                        )
                    )
            print(dg, method, "checked", flush=True)
    frame = pd.DataFrame(rows)
    if len(frame) != 16 or not np.isfinite(frame.select_dtypes("number")).all().all():
        raise ArithmeticError("Incomplete spatial comparison")
    frame.to_csv(dest / "stock_moving_modes.csv", index=False)
    np.savez_compressed(dest / "stock_moving_modes.npz", **archive)
    print(
        frame[frame.selection == "peak"][
            [
                "n",
                "method",
                "local_share",
                "other_relative_error",
                "random_volume_relative_error",
                "random_edge_relative_error",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    report(args.root, args.dest)
