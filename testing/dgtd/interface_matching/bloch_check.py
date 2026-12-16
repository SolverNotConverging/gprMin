"""Independent outgoing Bloch pencil, fundamental flux and two-period checks.

Use the same reference tetrahedra as the frozen scattering study. Here the
outgoing half-space is the stable deflating subspace of a spatial pencil.
No cell doubling, diagonalized open-cell resolvent or fitted load is used.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from itertools import permutations, product
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from scipy.linalg import block_diag, eig, ordqz, solve

from gprMax.dgtd.reference import ReferenceTet
from . import modal
from .sweep import digest, write_json


def projection(wave, m, l):
    """Project the physical staggered field on a tangential fine-cell sector."""
    *_, face, yz = modal.oblique.unit_cell(wave.p)
    phase = (np.array([wave.ky, wave.kz]) + 2 * np.pi * np.array([m, l])) / wave.r
    sample = np.zeros((len(face), 2), complex)
    for j, k in product(range(wave.r), repeat=2):
        y, z = ((yz + [j, k]) / wave.r).T
        factor = np.exp(-1j * (j * phase[0] + k * phase[1])) / wave.r**2
        sample[::2, 0] += factor * np.exp(0.5j * wave.ky) * (1 - z + z * np.exp(1j * wave.kz))
        sample[1::2, 1] += factor * np.exp(0.5j * wave.kz) * (1 - y + y * np.exp(1j * wave.ky))
    return phase, face @ sample @ wave.basis


def pencil(curl, trace, j, z, *, modes=False):
    """For outgoing multiplier d, internal traces are [u,d v], neighbors [v,d u]."""
    m = len(j)
    identity = np.eye(m)
    rot = block_diag(j, -j)
    volume = solve(z * np.eye(len(curl)) - curl, 0.5 * trace.T @ rot, check_finite=False)
    blocks = trace @ volume
    a, b = np.hsplit(blocks[:m], 2)
    c, d = np.hsplit(blocks[m:], 2)
    zero = np.zeros_like(a)
    lhs = np.block([[identity, -a], [zero, c]])
    rhs = np.block([[b, zero], [-d, identity]])
    _, _, alpha, beta, _, basis = ordqz(lhs, rhs, sort="iuc", output="complex", check_finite=False)
    if np.sum(abs(alpha) < abs(beta)) != m:
        raise ArithmeticError("Wrong number of outgoing Bloch roots")
    response = solve(basis[m:, :m].T, basis[:m, :m].T).T
    if not modes:
        return response, None
    # Left eigenvectors isolate modal amplitudes even when the full
    # transfer problem has repeated zero and infinite eigenvalues.
    roots, left, right = eig(lhs, rhs, left=True, right=True, check_finite=False)
    propagating = []
    for q in np.flatnonzero((abs(roots) < 1) & (abs(roots) > 1 - 2e-5)):
        value = roots[q]
        u, v = np.split(right[:, q], 2)
        psi = volume @ np.r_[v, value * u]
        dual = left[:, q].conj() @ rhs
        amplitude = dual / (dual @ right[:, q])
        flux = np.imag(v.conj() @ j @ u) / 4
        propagating.append((value, psi, amplitude, flux))
    return response, propagating


def overlap(p, k, psi, sign):
    ref = ReferenceTet(p)
    tet = np.array(
        [
            np.vstack((np.zeros(3), np.eye(3)[list(perm)].cumsum(axis=0)))
            for perm in permutations(range(3))
        ]
    )
    unit = k / np.linalg.norm(k)
    transverse = np.cross(unit, np.eye(3)[abs(unit).argmin()])
    polarization = transverse + sign * 1j * np.cross(unit, transverse)
    sample = np.exp(1j * (ref.nodes @ tet) @ k) @ np.linalg.cholesky(ref.mass)
    exact = np.kron(sample.ravel(), polarization)
    return abs(np.vdot(exact, psi)) ** 2 / np.vdot(psi, psi).real / np.vdot(exact, exact).real


def sector(wave, m, l, mu, *, modes=False):
    phase, proj = projection(wave, m, l)
    if np.linalg.norm(proj) < 1e-13:
        return np.zeros((2, 2), complex), None
    c0, cy, cz, t, j, _, _ = modal.oblique.unit_cell(wave.p)
    curl = c0.astype(complex)
    for k, block in zip(phase, (cy, cz)):
        curl += np.exp(1j * k) * block + np.exp(-1j * k) * block.T
    plus, p_modes = pencil(curl, t, j, mu / wave.r, modes=modes)
    minus, m_modes = pencil(curl, t, j, -mu / wave.r, modes=modes)
    # Impose E* = projection, H* = interior H on the left boundary.
    identity = np.eye(len(j))
    drive = 2 * np.vstack((proj, proj))
    ext = solve(np.block([[identity, minus], [plus, identity]]), drive)
    vp, vm = np.split(ext, 2)
    up, um = plus @ vp, minus @ vm
    current = proj.conj().T @ j @ (up - um) / (2j)
    if not modes:
        return current, None
    details = []
    for sign, roots, u, v in ((1, p_modes, up, vp), (-1, m_modes, um, vm)):
        for value, psi, dual, flux in roots:
            k = np.r_[np.angle(value), phase]
            similarity = overlap(wave.p, k, psi, sign)
            amp = dual @ np.vstack((u, v))
            details.append(
                dict(
                    sign=sign,
                    kx=k[0] * wave.r,
                    overlap=similarity,
                    decay=-np.log(abs(value)),
                    norm=sign * flux,
                    amplitude=amp,
                )
            )
    return current, details


def two_periods(wave, rows, alpha, radiation, gram):
    """Direct two-period fine-grid solve with a kick at 0 and at n.

    Radiation includes all odd bins, so a spurious subharmonic can appear.
    The two periods are separate unknowns with only a phase condition at 2T.
    """
    count = len(radiation)
    n = count // 2
    t, w = wave.t, wave.wc
    h = t / n
    c, m, r, _ = rows[0]
    z = np.exp(-1j * w * t)
    frequencies = (w * t + np.pi * np.arange(count)) / n
    i = np.arange(count)
    analysis = np.exp(1j * np.outer(frequencies, i)) / count
    synth = np.exp(-1j * np.outer(i + 0.5, frequencies))
    load = np.einsum("kl,lab,lj->kajb", synth, radiation, analysis, optimize=True).reshape(
        2 * count, 2 * count
    )
    eye = np.eye(2)
    integral = np.kron(np.tri(count) + 1 / (z * z - 1), eye)
    diff = np.eye(count, k=1, dtype=complex) - np.eye(count)
    diff[-1, 0] = z * z
    rate = np.kron(diff / h, eye)
    kicks = np.zeros((2 * count, 2), complex)
    ct = np.cos(w * t / 2)
    kicks[:2] = t * ct / m * eye
    kicks[2 * n : 2 * n + 2] = z * kicks[:2]
    extra = alpha * kicks / (c * h)
    stiffness = eye / m + np.diag([0, r * wave.q**2])
    current = -h * integral @ np.kron(np.eye(count), stiffness) - load
    edge = solve(c * rate - current, integral @ kicks + current @ extra)
    drive = edge + extra
    read = integral @ (kicks - h * drive / m) - alpha / m * (rate @ edge)
    norm = (1 / m - 2 * alpha / (m * m * c)) * eye + (alpha / (m * c)) ** 2 * (stiffness + gram)
    center = 0.5 * (read[:2] + read[-2:] / z**2) + 0.5j * t * np.sin(w * t / 2) * norm
    center *= (2 * np.sin(w * t / 2) / t) / wave.omega
    drive *= np.cos(wave.w * t / 2) / ct
    return center, drive.reshape(count, 2, 2)


def analyze(case, raw_path, output, double):
    start = time.time()
    key = case["case_id"]
    w = modal.Wave(case)
    with np.load(raw_path, allow_pickle=False) as raw:
        steps = [int(name.split("_")[1]) for name in raw.files if name.startswith("G_")]
        if len(steps) != 1:
            raise ValueError("This check needs one common fine clock per case")
        n = steps[0]
        mu = w.poles(n)[0][:1]
        if double:
            phi = (w.wc * w.t + np.pi * np.arange(2 * n)) / n
            mu = 2 * n * np.sin(phi / 2) / w.t
        load = np.zeros((len(mu), 2, 2), complex)
        gram = np.zeros((2, 2), complex)
        *_, trace, j, _, _ = modal.oblique.unit_cell(w.p)
        for a, b in product(range(w.r), repeat=2):
            _, projection_matrix = projection(w, a, b)
            if np.linalg.norm(projection_matrix) < 1e-13:
                continue
            lift = trace[: len(j)].T @ j @ projection_matrix
            gram += w.r * (lift.conj().T @ lift)
            for i, frequency in enumerate(mu):
                fundamental = (a, b, i) == (0, 0, 0)
                response, modes = sector(w, a, b, frequency, modes=fundamental)
                load[i] += response
                if fundamental:
                    branches = modes
                    sector0 = response
        np.testing.assert_allclose(gram, raw[f"L_{n}"], rtol=2e-13, atol=2e-13)
        err = float(abs(load[::2] - raw[f"G_{n}"][: len(load[::2])]).max())
        rel = float(np.max(abs(load[::2] - raw[f"G_{n}"][: len(load[::2])]) / (1 + abs(load[::2]))))
        if not np.isfinite(load).all() or rel > 1e-6:
            raise ArithmeticError(f"Independent DG load mismatch {err}, {rel}")
        physical = [q for q in branches if q["overlap"] > 0.95]
        if len(physical) not in (0, 2) or any(q["norm"] <= 0 for q in physical):
            raise ArithmeticError(f"Ambiguous physical branches {physical}")
        with raw_path.with_suffix(".csv").open() as f:
            records = [r for r in csv.DictReader(f) if r["calculation"] == "half-space"]
        if bool(physical) != (records[0]["fundamental_propagates"] == "True"):
            raise ArithmeticError("Fundamental propagation disagrees with cutoff test")
        arrays = dict(
            load=load,
            gram=gram,
            mu=mu,
            sector0=sector0,
            amplitude=np.array([q["amplitude"] for q in branches]),
            modes=np.array(
                [[q[k] for k in ("sign", "kx", "decay", "overlap", "norm")] for q in branches]
            ),
        )
        out = []
        for model in dict.fromkeys(r["model"] for r in records):
            metadata = next(r for r in records if r["model"] == model)
            spectrum = raw[f"half-space_{model}_spectrum"]
            principal = spectrum[0]
            scale = np.cos(w.w * w.t / (2 * n)) / np.cos(w.w * w.t / 2) / w.target
            p_sector = (principal.conj() * (sector0 @ principal)).real.sum(axis=0) * scale
            p_all = sum(q["norm"] * abs(q["amplitude"] @ principal) ** 2 for q in branches) * scale
            p_main = sum(q["norm"] * abs(q["amplitude"] @ principal) ** 2 for q in physical) * scale
            p_total = raw[f"half-space_{model}_power"][0]
            if np.max(abs(p_sector - p_all)) > 2e-4 or np.max(p_main - p_total) > 2e-4:
                raise ArithmeticError(
                    f"Unresolved modal power {p_sector}, {p_all}, {p_total}, {p_main}"
                )
            errors = {}
            if double:
                from .strip import _fit, _solve

                rows = np.array(json.loads(metadata["weights"]))
                port, trace = two_periods(w, rows, float(metadata["alpha"]), load, gram)
                solution = _solve(w, rows, port, 32)
                reflected, _, _ = _fit(w, solution, range(11, 19))
                forcing = solution[0, :2].copy()
                forcing[0] += 1j * w.q * solution[0, 4]
                trace = trace @ forcing
                demod = np.exp(1j * w.wc * w.t * np.arange(2 * n) / n)
                harmonics = np.fft.ifft(trace * demod[:, None, None], axis=0)
                errors = dict(
                    double_r_error=float(abs(reflected - raw[f"half-space_{model}_R"]).max()),
                    double_drive_error=float(abs(harmonics[::2] - spectrum).max()),
                    odd_max=float(abs(harmonics[1::2]).max()),
                )
                if not all(np.isfinite(v) and v < 1e-7 for v in errors.values()):
                    raise ArithmeticError(f"Two-period check failed {errors}")
                arrays[f"{model}_trace"] = trace
                arrays[f"{model}_R"] = reflected
            for j, pol in enumerate(("TM", "TE")):
                out.append(
                    dict(
                        case_id=key,
                        model=model,
                        pol=pol,
                        n=n,
                        double=double,
                        load_error=err,
                        relative_load_error=rel,
                        propagates=bool(physical),
                        min_overlap=min((q["overlap"] for q in physical), default=0.0),
                        kx=np.mean([q["kx"] for q in physical]) if physical else 0.0,
                        P0=p_total[j],
                        P_sector=p_sector[j],
                        P_main=p_main[j],
                        P_parasitic=p_total[j] - p_main[j],
                        closure=abs(p_all[j] - p_sector[j]),
                        **errors,
                    )
                )
    with (output / f"{key}.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out[0].keys())
        writer.writeheader()
        writer.writerows(out)
    np.savez_compressed(output / f"{key}.npz", **arrays)
    return dict(
        seconds=time.time() - start,
        load_error=err,
        rows=len(out),
        raw_sha256=digest(output / f"{key}.npz"),
        csv_sha256=digest(output / f"{key}.csv"),
        input_sha256=digest(raw_path),
        **errors,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Raw server folder with the four planar batches")
    parser.add_argument("output", type=Path)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--exclude", nargs="+", default=[])
    parser.add_argument(
        "--double", action="store_true", help="Check all frequency bins on a double period"
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    jobs = {}
    for group in ("pilot", "angles", "holdout", "transfer"):
        folder = args.root / group
        source = json.loads((folder / "manifest.json").read_text())
        for key, case in source["jobs"].items():
            if key in args.exclude or (args.ids and key not in args.ids):
                continue
            f = folder / f"{key}.npz"
            if digest(f) != source["completed"][key]["raw_sha256"]:
                raise ValueError(f"Unverified input {f}")
            jobs[key] = dict(case=case, input=str(f))
    if not jobs or (args.ids and set(jobs) != set(args.ids)):
        raise ValueError("Unexpected case list")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    path = out / "manifest.json"
    report = dict(
        jobs=jobs,
        argv=sys.argv,
        pid=os.getpid(),
        start=time.time(),
        double=args.double,
        source=digest(Path(__file__)),
        status="running",
        completed={},
        failed={},
    )
    write_json(path, report)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(analyze, j["case"], Path(j["input"]), out, args.double): k
            for k, j in jobs.items()
        }
        for f in as_completed(futures):
            key = futures[f]
            try:
                data = f.result()
                print(key, "error", data["load_error"], "seconds", data["seconds"], flush=True)
                report["completed"][key] = data
            except Exception:
                report["failed"][key] = traceback.format_exc()
                print(key, report["failed"][key], flush=True)
            write_json(path, report)
    report.update(status="failed" if report["failed"] else "complete", end=time.time())
    write_json(path, report)
    return int(bool(report["failed"]))


if __name__ == "__main__":
    sys.exit(main())
