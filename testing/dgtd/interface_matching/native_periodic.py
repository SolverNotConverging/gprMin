"""Check harmonic balance of all three exterior rows using the compiled Yee curls.

Start from the modal reflection in the unmodified host. Continue its fields
inwards across the modified rows. The independently solved fine period
supplies the interface port. A manufactured-field residual tests one native
step for every polarization and face, without simulating a closed cavity.
"""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gprMax import config
from gprMax.cython.fields_updates_normal import update_electric, update_magnetic
from . import modal, native_strip, strip
from .planar_report import PLANAR, table
from .sweep import digest, write_json

LENGTH = 10


def extend(wave, rows, reflection):
    """Continue the exterior traveling waves through the three rows to v[0]."""
    z = np.arange(LENGTH)[:, None, None]
    q, w, x = wave.q, wave.omega, wave.x
    adm = wave.admittance
    unit = np.eye(2)
    gain = np.sqrt(adm)
    backward = reflection * gain[None, :] / gain[:, None]

    def directional(j, sign):
        return np.exp(-1j * j * x) * unit + sign * np.exp(1j * j * x) * backward

    e = directional(z, 1)
    v = adm[:, None] * directional(z + 0.5, -1)
    # Normal fields at the magnetic and electric longitudinal coordinates.
    ex = -q / w * v[:, 0]
    hn = q / w * e[:, 1]
    c, m, r, b = np.vstack([rows, np.ones(4)]).T
    for j in (3, 2, 1):
        hn[j] = (q * r[j] / w) * e[j, 1]
        v[j - 1] = v[j] + 1j * w * c[j] * e[j]
        v[j - 1, 1] -= 1j * q * hn[j]
        ex[j - 1] = -q * b[j - 1] / w * v[j - 1, 0]
        if j > 1:
            e[j - 1] = e[j] + 1j * w * m[j - 1] * v[j - 1]
            e[j - 1, 0] += 1j * q * ex[j - 1]
    # Shared E and H normal to the boundary live on the fast clock.
    e[0] = 0
    hn[0] = 0
    return e, v, ex, hn


def residual(wave, solution, returned, link, coefficients, axis, sign):
    e, v, ex, hn = solution
    ids, axes, lines = native_strip.normal(axis, sign, LENGTH, link, coefficients)
    shape = tuple(n - 1 for n in ids.shape[1:])
    impedance = np.sqrt(config.m0 / config.e0)
    half = np.exp(-0.5j * wave.w * wave.t)
    transverse = np.exp(0.5j * np.array([wave.ky, wave.kz]))
    rotation = transverse[:, None] * wave.basis
    electric = rotation @ e
    magnetic = sign * (rotation @ v) / impedance
    center = sign * (rotation @ returned) * half / impedance
    values = [
        sign * ex,
        electric[:, 0],
        electric[:, 1],
        transverse.prod() * hn / impedance,
        -magnetic[:, 1],
        magnetic[:, 0],
    ]
    state = np.zeros((2, 6, *ids.shape[1:]), complex)
    local = state.transpose((0, 1, *(2 + i for i in axes)))
    slots = [local[:, component, line, 1, 1] for component, line in lines]
    for i, initial in enumerate(values):
        slots[i][:] = initial.T if i < 3 else initial.T / half

    def apply(kernel, group, shift, table):
        # Impose only the one-step Bloch translates read by the native curl.
        a = local[:, group]
        a[:, :, :, 1 + shift, 1] = np.exp(1j * shift * wave.ky) * a[:, :, :, 1, 1]
        a[:, :, :, 1, 1 + shift] = np.exp(1j * shift * wave.kz) * a[:, :, :, 1, 1]
        for polarization in state:
            for quad in (polarization.real, polarization.imag):
                work = quad.copy()
                kernel(*shape, -1, 1, table, ids, *work)
                quad[:] = work

    apply(update_magnetic, slice(0, 3), 1, coefficients.updatecoeffsH)
    slots[4][:, 0] = -center[1]
    slots[5][:, 0] = center[0]
    apply(update_electric, slice(3, 6), -1, coefficients.updatecoeffsE)
    errors = []
    for i in range(6):
        # Skip the fast slots, and the one-sided outer boundary of the scratch array.
        begin = 0 if i in (0, 4, 5) else 1
        multiplier = half**2 if i < 3 else half
        diff = slots[i].T - multiplier * values[i]
        if i >= 3:
            diff *= impedance
        errors.append(abs(diff[begin:-1]).max(axis=0))
    return np.asarray(errors)


def check(solver, selected, dest):
    grid = solver.updates.grid
    geom = grid.dgtd_geometry
    link = geom.link
    coeff = solver.updates.bulk_coefficients
    n = 2 * solver.dgtd.steps
    units = 1 / (native_strip.DX * np.sqrt(config.m0 * config.e0))
    alpha = link.filter_weight * units**2
    rows = modal.WHITNEY if link.storage is None else link.storage.rows
    for case, path in selected:
        wave = modal.Wave(case)
        np.testing.assert_allclose(grid.dt * units, wave.t, rtol=0, atol=2e-12)
        with np.load(path, allow_pickle=False) as data:
            radiation, gram = data[f"G_{n}"], data[f"L_{n}"]
        reflection, _ = modal.response(wave, rows, alpha, radiation, gram)
        port, _ = strip.fine_period(wave, rows, alpha, radiation, gram)
        fields = extend(wave, rows, reflection)
        forcing = fields[0][1].copy()
        forcing[0] += 1j * wave.q * fields[2][0]
        returned = port @ forcing
        mismatch = abs(fields[1][0] - returned).max(axis=0)
        for axis, sign in product(range(3), (1, -1)):
            errors = residual(wave, fields, returned, link, coeff, axis, sign)
            if not max(errors.max(), mismatch.max()) < 2e-10 or not np.isfinite(mismatch).all():
                raise ArithmeticError(f"{case['case_id']} {axis=} {sign=} {errors=} {mismatch=}")
            for j, pol in enumerate(("TM", "TE")):
                co, cross = reflection[j, j], reflection[1 - j, j]
                dest.append(
                    dict(
                        case_id=case["case_id"],
                        profile=link.profile,
                        pol=pol,
                        face="xyz"[axis] + ("min" if sign == 1 else "max"),
                        n=n,
                        requested_T=wave.t,
                        host_T=grid.dt * units,
                        alpha=alpha,
                        cap=geom.metadata["interface_bound_s2_inv"] / units**2,
                        mesh=geom.metadata["mesh_sha256"],
                        co_re=co.real,
                        co_im=co.imag,
                        cross_re=cross.real,
                        cross_im=cross.imag,
                        port=mismatch[j],
                        E=errors[:3, j].max(),
                        ZH=errors[3:, j].max(),
                    )
                )
        print("checked", link.profile, case["case_id"], n, flush=True)


def batches(root, folder, subset):
    groups = defaultdict(list)
    for batch in PLANAR:
        source = root / batch
        manifest = json.loads((source / "manifest.json").read_text())
        for key, case in manifest["jobs"].items():
            if subset and key not in subset:
                continue
            path = source / f"{key}.npz"
            if digest(path) != manifest["completed"][key]["raw_sha256"]:
                raise ValueError("Changed radiation data")
            wave = modal.Wave(case)
            groups[wave.p, wave.r, case["host_courant_factor"]].append((case, path))
    expected = set(subset or {"S001", "S002", *(f"Y{j:03}" for j in range(1, 249))})
    keys = [item["case_id"] for group in groups.values() for item, _ in group]
    if sorted(keys) != sorted(expected):
        raise ValueError("Unexpected cases")
    folder.mkdir()
    output = []
    for (p, r, factor), jobs in groups.items():
        for method in ("none", "three-row"):
            sub = folder / f"p{p}-r{r}-{factor}-{method}"

            def measure(solver, iterator, selected=jobs):
                check(solver, selected, output)

            native_strip.run_box(sub, method, jobs[0][0], measure)
            pd.DataFrame(output).to_csv(folder / "results.csv", index=False)
    write_json(
        folder / "checks.json",
        dict(
            source=digest(Path(__file__)),
            setup=digest(Path(native_strip.__file__)),
            data=digest(folder / "results.csv"),
            boxes={f.parent.name: digest(f) for f in folder.glob("*/box.h5")},
        ),
    )


def report(folder, dest):
    info = json.loads((folder / "checks.json").read_text())
    if info != dict(
        source=digest(Path(__file__)),
        setup=digest(Path(native_strip.__file__)),
        data=digest(folder / "results.csv"),
        boxes={f.parent.name: digest(f) for f in folder.glob("*/box.h5")},
    ):
        raise ValueError("Unverified host data or sources")
    frame = table(folder / "results.csv")
    keys = ["case_id", "pol", "profile"]
    left = frame[frame.face == "xmin"].copy()
    pairs = table(dest / "planar_pairs.csv")
    expected = set(
        product(
            pairs.case_id.unique(),
            ("TM", "TE"),
            ("none", "three-row"),
            ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"),
        )
    )
    if (
        len(frame) != 6000
        or len(info["boxes"]) != 16
        or set(frame[keys + ["face"]].itertuples(index=False, name=None)) != expected
        or len(left) != 1000
    ):
        raise ValueError("Incomplete native sweep")
    if (
        not np.isfinite(frame.select_dtypes("number")).all().all()
        or (frame[["port", "E", "ZH"]].max() >= 2e-10).any()
    ):
        raise ValueError("Invalid residual")
    ref = table(dest / "cap_sensitivity.csv")
    clocks = left.merge(pairs, on=["case_id", "pol"], how="left", validate="many_to_one")
    np.testing.assert_array_equal(clocks.n_x, clocks.n_y)
    if len(ref) != 904 or left.groupby("case_id").mesh.nunique().max() != 1:
        raise ValueError("Missing box checks or unmatched meshes")
    old = ref.merge(left, on=keys, how="left", validate="one_to_one")
    for col in ("co_re", "co_im", "cross_re", "cross_im", "alpha", "n"):
        np.testing.assert_allclose(old[col + "_x"], old[col + "_y"], atol=2e-10, rtol=0)
    frame.to_csv(
        dest / "native_periodic.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print(len(frame), "measurements", len(old), "earlier cap checks")
    print(frame.groupby("profile")[["port", "E", "ZH"]].max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--report", action="store_true")
    group.add_argument("--ids", nargs="+")
    args = parser.parse_args()
    if args.report:
        report(args.root, args.path)
    else:
        batches(args.root, args.path, args.ids)
