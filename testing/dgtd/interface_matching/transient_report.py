"""Audit pulses on multiple finite strips and compare complex reflection at the join."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

from .charts import COLORS, LABELS, MUTED, heading, plt, save
from .modal import WHITNEY, Wave, variants
from .sweep import cases, digest, write_json
from .transient import advance_port, extract, harmonics, march, projection


def impulse_backend_check(left, right):
    """Compare all CPU and GPU sector impulse samples before summing over sectors."""
    a, b = [json.loads((root / "manifest.json").read_text()) for root in (left, right)]
    for key in ("case", "depth", "n", "steps", "h", "source"):
        if a[key] != b[key]:
            raise ValueError(f"Different {key} for impulse backend check")
    if (a["backend"], b["backend"]) != ("numpy", "cupy"):
        raise ValueError("Expected NumPy and CuPy control records")
    for root in (left, right):
        list(kernels([root]))
    rows = []
    for name in a["completed"]:
        x, y = [np.load(root / (name + ".npy"), allow_pickle=False) for root in (left, right)]
        err = np.linalg.norm(x - y) / np.linalg.norm(x)
        if not err < 1e-12:
            raise ArithmeticError(f"CPU and GPU impulse mismatch in {name}")
        rows.append(dict(sector=name, fine_steps=len(x), relative_L2=err, peak=abs(x - y).max()))
    return pd.DataFrame(rows)


def impulse_poles(case, depth, n, pair, response, eta=0.16):
    """Check a damped transform of each raw half-staggered impulse, before summing.

    The independent spatial pencil and this damping are used only here. The
    finite pulse itself uses the undamped samples, including the late tail.
    """
    from .bloch_check import sector

    wave = Wave(case, eta=eta)
    if eta * wave.t * len(response) / n < 35:
        raise ValueError("Damped diagnostic would truncate a significant tail")
    mu, _, phi = wave.poles(n)
    time = np.arange(len(response)) + 0.5
    checks = []
    for q in sorted({0, 1, 2, n // 4, n // 2, n - 1}):
        measured = (np.exp(1j * phi[q] * time) @ response.reshape(len(time), 4)).reshape(2, 2)
        expected = sector(wave, *pair, mu[q])[0]
        error = float(abs(measured - expected).max())
        if not error < 2e-10:
            raise ArithmeticError(f"Damped impulse mismatch for sector {pair}, bin {q}")
        checks.append(
            dict(
                case_id=case["case_id"],
                depth=depth,
                n=n,
                m=pair[0],
                l=pair[1],
                bin=q,
                eta=eta,
                amplitude=abs(expected).max(),
                max_error=error,
            )
        )
    return checks


def complete_diagonal(inputs, parts, depth):
    """Use y/z interchange only after independently measuring every pair at another depth.

    For equal positive y and z phase, the first polarization is even and
    the second odd. Swapping the axes permutes the six tetrahedra and
    conjugates the dual, two-port electric response by diag(1,-1).
    """
    case, n, steps = inputs[depth]
    wave = Wave(case)
    if not (wave.ky > 0 and np.isclose(wave.ky, wave.kz, atol=1e-14, rtol=0)):
        raise ValueError("Expected diagonal transverse incidence")
    d = np.diag([1.0, -1.0])
    all_pairs = set(product(range(wave.r), repeat=2))
    upper = {(m, l) for m, l in all_pairs if m <= l}
    if parts[depth].keys() != upper:
        raise ValueError("Need the entire upper triangle on the extended strip")
    checks = []
    for other, data in parts.items():
        if other == depth:
            continue
        if inputs[other] != (case, n, steps) or data.keys() != all_pairs:
            raise ValueError("Need all independently measured mirrored sectors")
        for m, l in sorted(upper):
            diff = data[m, l] - d @ data[l, m] @ d
            relative = np.linalg.norm(diff) / np.linalg.norm(data[m, l])
            if not (relative < 1e-8 and abs(diff).max() < 1e-10):
                raise ArithmeticError(f"Mirror symmetry failed at {other}, {m}, {l}")
            checks.append(
                dict(depth=other, m=m, l=l, relative_L2=relative, max_error=abs(diff).max())
            )
    if not checks:
        raise ValueError("Missing transverse symmetry control")
    for m, l in sorted(all_pairs - upper):
        parts[depth][m, l] = d @ parts[depth][l, m] @ d
    return checks


def kernels(folders, *, pole_checks=None, symmetry_depth=None, symmetry_checks=None):
    """Include complete, verified sectors from restarts, each exactly once."""
    inputs, parts = {}, {}
    for folder in folders:
        m = json.loads((folder / "manifest.json").read_text())
        if m["source"] != digest(Path(__file__).with_name("transient.py")) or m["failed"]:
            raise ValueError(f"Unverified impulse run {folder}")
        if m["backend"] == "numpy-sparse":
            from .sparse_pulse import sources

            checks = m.get("dense_checks", [])
            if m.get("sources") != sources() or len(checks) != len(m["completed"]):
                raise ValueError(f"Unverified sparse chain sources in {folder}")
            for test in checks:
                if (test["depth"], test["steps"]) != (16, 1200) or not (
                    0 <= test["relative"] < 1e-12 and 0 <= test["peak"] < 1e-12
                ):
                    raise ArithmeticError(f"Invalid dense impulse control in {folder}")
        case, depth, n, steps = m["case"], m["depth"], m["n"], m["steps"]
        w = Wave(case)
        if case not in cases() or not np.isclose(w.t / n, m["h"], atol=0, rtol=1e-15):
            raise ArithmeticError("Unknown phase or step")
        if depth in inputs and inputs[depth] != (case, n, steps):
            raise ValueError("Cannot mix different impulse inputs")
        inputs[depth] = (case, n, steps)
        for key, record in m["completed"].items():
            job = m["jobs"][key]
            file = folder / (key + ".npy")
            if record["sha256"] != digest(file):
                raise ValueError(f"Impulse checksum failure {file}")
            pair = (job["m"], job["l"])
            angle, lift = projection(w, *pair)
            np.testing.assert_allclose(job["phase"], angle, rtol=1e-14, atol=1e-15)
            np.testing.assert_allclose(job["projection_norm"], np.linalg.norm(lift), rtol=1e-14)
            if key != f"d{depth}-m{pair[0]}-l{pair[1]}" or job["fine_step"] != steps * n:
                raise ValueError("Wrong sector or fine record duration")
            response = np.load(file, allow_pickle=False)
            if response.shape != (steps * n, 2, 2) or not np.isfinite(response).all():
                raise ValueError(f"Invalid impulse {file}")
            np.testing.assert_allclose(response, response.conj().swapaxes(1, 2), atol=1e-11)
            if pair in parts.setdefault(depth, {}):
                raise ValueError("Duplicate DG sector")
            if pole_checks is not None:
                pole_checks.extend(impulse_poles(case, depth, n, pair, response))
            parts[depth][pair] = response
    if symmetry_depth:
        symmetry_checks.extend(complete_diagonal(inputs, parts, symmetry_depth))
    for depth, (case, n, steps) in sorted(inputs.items()):
        w = Wave(case)
        expected = {
            (a, b)
            for a, b in product(range(w.r), repeat=2)
            if np.linalg.norm(projection(w, a, b)[1]) >= 1e-13
        }
        if parts[depth].keys() != expected:
            raise ValueError("Missing incident Bloch sector")
        yield case, depth, n, steps, sum(parts[depth][p] for p in sorted(expected))


def transmitted(wave, kernel, trace, incident, spectrum):
    """Power from the measured electric drive and the finite stack's dual magnetic return."""
    steps, n = trace.shape[:2]
    count = steps * n
    drive = trace.reshape(count, 2, 2)
    returned = np.zeros_like(drive)
    for j in range(2):
        returned += fftconvolve(kernel[:count, :, j, None], drive[:, None, j, :], axes=0)[:count]
    phase = np.exp(1j * wave.w * wave.t * (0.5 + np.arange(count) / n))
    samples = returned.reshape(steps, n, 2, 2)
    envelope = np.einsum("ij,ijab->jab", phase.reshape(steps, n), samples)
    # A half fine step of phase for each folded frequency aligns H with E.
    phi = (wave.w * wave.t + 2 * np.pi * np.arange(n)) / n
    load = (np.fft.ifft(envelope, axis=0) @ np.linalg.inv(incident)) * np.exp(
        0.5j * phi[:, None, None]
    )
    power = (spectrum.conj() * load).real.sum(axis=1)
    power *= np.cos(phi[:, None] / 2) / (np.cos(wave.w * wave.t / 2) * wave.target)
    return samples, load, power


def experiment(case, depth, n, steps, kernel, reference, archive, sources):
    """Measure reflection using two sets of planes on the incident side."""
    wave = Wave(case)
    h = wave.t / n
    if steps % 2 or 2 * depth / wave.r <= steps * wave.t:
        raise ValueError("Keep the nominal DG back-wall round trip beyond both records")
    np.testing.assert_allclose(kernel[0] / h, reference[f"L_{n}"], rtol=1e-12, atol=1e-12)
    results = []
    models = [("Uniform", WHITNEY, 0, (n, 0, 0)), *variants(wave)]
    for model, rows, scale, (count, alpha, _) in models:
        if count != n:
            raise ValueError("Wrong impulse clock")
        uniform = model == "Uniform"
        if not uniform:
            port, drive = advance_port(kernel, rows, n, h, alpha, wave.q)
        for length, source in product([steps // 2, steps], sources):
            tag = f"d{depth}_t{length}_s{source}_{model}"
            args = () if uniform else (rows, port)
            fields, kicks = march(wave, length, source, *args)
            measured, incident, err, cond = extract(wave, fields, range(4, 9))
            moved, _, other_error, _ = extract(wave, fields, range(10, 15))
            # In addition to changing the source duration with the full record,
            # independently double just the observation tail of the SAME pulse.
            end = int(np.ceil(0.60 * length))
            cut = end + (length - end) // 2
            short, _, short_error, _ = extract(wave, fields[:cut], range(4, 9))
            archive[tag + "_fields"] = fields
            archive[tag + "_R"] = measured
            archive[tag + "_short_tail_R"] = short
            archive[tag + "_incident"] = incident
            if uniform:
                expected = np.zeros((2, 2), complex)
                delta = np.zeros(2)
            else:
                spectrum, trace = harmonics(wave, kicks, drive[: n * length], incident)
                returned, load, transmitted_power = transmitted(
                    wave, kernel, trace, incident, spectrum
                )
                archive[tag + "_spectrum"] = spectrum
                archive[tag + "_return_spectrum"] = load
                archive[tag + "_power"] = transmitted_power
                archive[tag + "_kicks"] = kicks
                if source == sources[0] and length == steps:
                    archive[tag + "_fine_trace"] = trace
                    archive[tag + "_fine_return"] = returned
                expected = reference[f"half-space_{model}_R"]
                delta = abs(spectrum - reference[f"half-space_{model}_spectrum"]).max(axis=(0, 1))
                expected_power = reference[f"half-space_{model}_power"]
            if not np.isfinite([err, cond, other_error, *delta]).all():
                raise ArithmeticError(f"Invalid pulse response {tag}")
            for j, pol in enumerate(("TM", "TE")):
                co, cross = measured[j, j], measured[1 - j, j]
                power = np.sum(abs(measured[:, j]) ** 2)
                predicted = np.sum(abs(expected[:, j]) ** 2)
                flux = {}
                if not uniform:
                    bins = transmitted_power[:, j]
                    flux = dict(
                        dB_error=10 * np.log10(power / predicted),
                        drive_re=spectrum[0, j, j].real,
                        drive_im=spectrum[0, j, j].imag,
                        drive_phase_deg=np.angle(spectrum[0, j, j], deg=True),
                        P0=bins[0],
                        P_other=bins[1:].sum(),
                        min_bin=bins.min(),
                        balance_error=1 - power - bins.sum(),
                        max_bin_error=abs(bins - expected_power[:, j]).max(),
                    )
                results.append(
                    dict(
                        case_id=case["case_id"],
                        calculation="finite pulse",
                        depth=depth,
                        steps=length,
                        source=source,
                        n=n,
                        h=h,
                        ky=wave.ky,
                        kz=wave.kz,
                        xi=wave.x,
                        model=model,
                        scale=scale,
                        alpha=alpha,
                        pol=pol,
                        co_re=co.real,
                        co_im=co.imag,
                        cross_re=cross.real,
                        cross_im=cross.imag,
                        phase_deg=np.angle(co, deg=True),
                        total_dB=10 * np.log10(power),
                        **flux,
                        short_tail_steps=cut - end,
                        full_tail_steps=length - end,
                        short_tail_fit_error=short_error,
                        tail_change=max(abs(short[:, j] - measured[:, j])),
                        incident=np.linalg.norm(incident[:, j]),
                        fit_error=max(err, other_error),
                        condition=cond,
                        moved_probes=max(abs(moved[:, j] - measured[:, j])),
                        complex_error=max(abs(expected[:, j] - measured[:, j])),
                        max_harmonic_error=delta[j],
                    )
                )
            print(tag, "complex error", abs(measured - expected).max(), flush=True)
    return pd.DataFrame(results)


def compare(first, second):
    """Maximum complex-amplitude difference over all other factors."""
    return max(
        abs(
            first[f"{name}_re"].to_numpy()
            - second[f"{name}_re"].to_numpy()
            + 1j * (first[f"{name}_im"].to_numpy() - second[f"{name}_im"].to_numpy())
        ).max()
        for name in ("co", "cross")
    )


def depth_control(frame, impulses, dest):
    """Compare the unwindowed unit impulse and the narrower band measurement separately."""
    depth = max(impulses)
    longest = frame[(frame.depth == depth) & (frame.steps == frame.steps.max())]
    control = longest[longest.model != "Uniform"]
    reference = impulses[depth]
    steps = int(longest.steps.iloc[0])
    delta, summary = {}, []
    for shorter in sorted(impulses.keys() - {depth}):
        difference = abs(impulses[shorter] - reference).reshape(steps, -1).max(axis=1)
        delta[f"d{shorter}_vs_d{depth}"] = difference
        above = np.flatnonzero(difference > 1e-12)
        other = frame[
            (frame.depth == shorter) & (frame.steps == steps) & (frame.model != "Uniform")
        ]
        if (
            not other[["source", "model", "pol"]]
            .reset_index(drop=True)
            .equals(control[["source", "model", "pol"]].reset_index(drop=True))
        ):
            raise ValueError("Mismatched depth controls")
        summary.append(
            dict(
                case_id=control.case_id.iloc[0],
                depth=shorter,
                reference_depth=depth,
                steps=steps,
                first_step_over_1e_12=int(above[0]) if len(above) else None,
                max_impulse_change=difference.max(),
                max_R_change=compare(other, control),
                max_total_dB_change=abs(
                    other.total_dB.to_numpy() - control.total_dB.to_numpy()
                ).max(),
                max_P0_change=abs(other.P0.to_numpy() - control.P0.to_numpy()).max(),
                max_P_other_change=abs(other.P_other.to_numpy() - control.P_other.to_numpy()).max(),
            )
        )
    pd.DataFrame(summary).to_csv(dest / "pulse_depth.csv", index=False)
    pd.DataFrame(delta).to_csv(dest / "pulse_echo.csv", index_label="host_step")


def pulse_plot(frame, archive, dest):
    depth, length, source = frame.depth.max(), frame.steps.max(), frame.source.min()
    tag = f"d{depth}_t{length}_s{source}_"
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7), sharex=True)
    case = next(c for c in cases() if c["case_id"] == frame.case_id.iloc[0])
    heading(
        fig,
        f"{case['case_id']}  ·  Pulse at {case['theta_deg']}° incidence and {case['phi_deg']}° azimuth",
        f"Plane −7 at {case['host_cpw']} cells per wavelength and Courant factor {case['host_courant_factor']}. "
        "An unbroken Yee line supplies the incident field.",
    )
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.16, top=0.79, wspace=0.23, hspace=0.33)
    for j, pol in enumerate(("TM", "TE")):
        ref = archive[tag + "Uniform_fields"][:, 6, j, j]
        amplitude = max(abs(ref))
        axes[0, j].plot(ref.real / amplitude, color=MUTED, lw=1.1)
        axes[0, j].set_title(pol + "  ·  incident field", loc="left")
        axes[1, j].set_title(pol + "  ·  reflected field", loc="left")
        main = "Clock rule" if "Clock rule" in set(frame.model) else "Combined"
        for model in ("Whitney", main):
            diff = archive[tag + model + "_fields"][:, 6, j, j] - ref
            axes[1, j].plot(
                100 * diff.real / amplitude,
                color=COLORS[model],
                lw=1,
                label=LABELS[model]
                if model == "Whitney"
                else "Three rows with clock correction"
                if main == "Clock rule"
                else "Three rows",
            )
        axes[1, j].set_xlabel("Host step")
        axes[1, j].set_xlim(0, length)
    axes[0, 0].set_ylabel("Relative E")
    axes[1, 0].set_ylabel("Residual E (%)")
    fig.legend(
        *axes[1, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.52, 0.02),
    )
    save(fig, dest, "pulse")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--batches", nargs="+", required=True)
    parser.add_argument("--sources", nargs="+", type=int, default=[18, 26])
    parser.add_argument("--reference", default="pilot", help="Verified half-space batch")
    parser.add_argument("--backend-check", nargs=2, metavar=("CPU", "GPU"))
    parser.add_argument(
        "--symmetry-depth", type=int, help="Diagonal incidence, measured upper triangle"
    )
    parser.add_argument("--name", default="pulse-traces", help="New raw trace directory")
    args = parser.parse_args()
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    if args.backend_check:
        impulse_backend_check(*(args.root / f for f in args.backend_check)).to_csv(
            dest / "pulse_backends.csv", index=False
        )
    raw = args.root / args.name
    raw.mkdir(parents=True, exist_ok=False)
    archive, results, poles, mirrors, impulses = {}, [], [], [], {}
    for params in kernels(
        [args.root / name for name in args.batches],
        pole_checks=poles,
        symmetry_depth=args.symmetry_depth,
        symmetry_checks=mirrors,
    ):
        key = params[0]["case_id"]
        impulses[params[1]] = params[-1]
        batch = args.root / args.reference
        manifest = json.loads((batch / "manifest.json").read_text())
        file = batch / f"{key}.npz"
        if (
            manifest["jobs"][key] != params[0]
            or digest(file) != manifest["completed"][key]["raw_sha256"]
        ):
            raise ValueError(f"Unexpected reference result {file}")
        with np.load(file, allow_pickle=False) as reference:
            results.append(experiment(*params, reference, archive, args.sources))
    df = pd.concat(results, ignore_index=True)
    if mirrors:
        pd.DataFrame(mirrors).to_csv(dest / "pulse_symmetry.csv", index=False)
    # Uniform continuation has no DG trace and zero theoretical reflection.
    # Its DG fluxes and logarithmic error relative to zero are undefined.
    numeric = df[df.model != "Uniform"].select_dtypes("number")
    controls = df[df.model == "Uniform"].select_dtypes("number").dropna(axis=1, how="all")
    if (
        not np.isfinite(numeric).all().all()
        or not np.isfinite(controls).all().all()
        or not all(np.isfinite(a).all() for a in archive.values())
    ):
        raise ArithmeticError("Nonfinite pulse data")
    np.savez_compressed(raw / "fields.npz", **archive)
    np.savez_compressed(
        dest / "pulse_spectra.npz",
        **{k: v for k, v in archive.items() if k.endswith(("_spectrum", "_power"))},
    )
    factors = ["depth", "source", "steps", "pol", "model"]
    df = df.sort_values(factors)
    # Use the uniform record with the same source, duration and probes.
    # As in the periodic study, flag a reflection within 100 amplitude
    # factors of the numerical floor. Keep these measurements in the table.
    floor = df[df.model == "Uniform"][factors[:-1] + ["total_dB"]]
    df = df.merge(
        floor.rename(columns={"total_dB": "floor_dB"}),
        on=factors[:-1],
        how="left",
        validate="many_to_one",
    )
    if df.floor_dB.isna().any():
        raise ValueError("Missing uniform pulse control")
    df["signal_above_uniform_dB"] = df.total_dB - df.floor_dB
    df["near_null"] = (df.model != "Uniform") & (df.signal_above_uniform_dB < 40)
    df.to_csv(dest / "pulse.csv", index=False)
    pd.DataFrame(poles).sort_values(["depth", "m", "l", "bin"]).to_csv(
        dest / "pulse_poles.csv", index=False
    )
    summary = {"damped_max_error": max(row["max_error"] for row in poles)}
    for variable in ("depth", "steps", "source"):
        levels = sorted(df[variable].unique())
        if len(levels) < 2:
            raise ValueError(f"Missing control for {variable}")
        changes = []
        for a, b in combinations(levels, 2):
            first, second = df[df[variable] == a], df[df[variable] == b]
            other = [f for f in factors if f != variable]
            if df.case_id.nunique() != 1 or not first[other].reset_index(drop=True).equals(
                second[other].reset_index(drop=True)
            ):
                raise ValueError("Unbalanced pulse design")
            changes.append(float(compare(first, second)))
            if variable == "depth":
                summary[f"depth_{a}_{b}_change"] = changes[-1]
        summary[variable + "_change"] = max(changes)
    longer = df[df.steps == df.steps.max()]
    summary["min_incident"] = float(df.incident.min())
    summary["near_null_count"] = int(df.near_null.sum())
    summary["long_near_null_count"] = int(longer.near_null.sum())
    summary["long_min_bin"] = float(longer.min_bin.min())
    summary["long_min_signal_over_uniform_dB"] = float(
        longer[longer.model != "Uniform"].signal_above_uniform_dB.min()
    )
    for field in (
        "complex_error",
        "moved_probes",
        "max_harmonic_error",
        "condition",
        "fit_error",
        "tail_change",
        "balance_error",
        "max_bin_error",
    ):
        summary["long_" + field] = float(longer[field].abs().max())
    summary["long_uniform_dB"] = float(longer[longer.model == "Uniform"].total_dB.max())
    summary["long_max_abs_dB_error"] = float(longer.dB_error.abs().max())
    depth_control(df, impulses, dest)
    write_json(dest / "pulse_checks.json", summary)
    write_json(
        raw / "manifest.json",
        dict(
            batches=args.batches,
            symmetry_depth=args.symmetry_depth,
            sources=args.sources,
            reference=args.reference,
            file_sha256=digest(raw / "fields.npz"),
            checks=summary,
        ),
    )
    pulse_plot(df, archive, dest)
    print(summary)


if __name__ == "__main__":
    main()
