"""Check the PEC reference and the errors across the recorded solid angle.

Reconstruct both Mie polarizations in extended precision using radial
power series and derivatives of explicit Legendre polynomials. This check
uses no spherical special functions or shared sphere reference code.
"""

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .charts import INK, ORANGE, BLUE, heading, plt, save

REAL = np.longdouble
PI = np.arccos(REAL(-1))
RADIUS = REAL("0.016")
C = REAL(299792458)
ORDERS = 32
BASE = (
    "spheres",
    "p2-controls",
    "p3-controls",
    "refined",
    "stock-controls",
    "stock-order",
    "windows-gpu",
)
EXTRAS = (
    "stock-range-p2-pec",
    "stock-range-p3-pec",
    "mode-windows",
    "factor-windows",
    *(f"stock-band-{dg}" for dg in (0.75, 0.64, 0.54, 0.36)),
    *(f"isolation-{dg}" for dg in (0.75, 0.64, 0.54, 0.36)),
)
COARSE = tuple(f"windows-coarse{p}-{d}" for p in (8, 12) for d in ("axial", "face"))


def radial(frequencies):
    k = 2 * PI / C * np.asarray(frequencies, dtype=REAL)
    x = k * RADIUS
    if x.ndim != 1 or not np.all((x > 0) & (x < 4)):
        raise ValueError("Use the experiment's ka range, 0 < ka < 4")
    prev = -np.cos(x)
    irregular = prev / x - np.sin(x)
    coefficient = x
    for n in range(1, ORDERS + 1):
        # x j_n starts with x^(n+1)/(2n+1)!!. Differentiate every term.
        coefficient = coefficient * x / (2 * n + 1)
        term = coefficient
        regular = term.copy()
        derivative = (n + 1) * term / x

        for m in range(1, 33):
            term = -term * x**2 / (2 * m * (2 * n + 2 * m + 1))
            regular += term
            derivative += (n + 1 + 2 * m) * term / x
        slope = prev - n * irregular / x
        a = -derivative / (derivative + 1j * slope)
        b = -regular / (regular + 1j * irregular)
        yield n, a, b
        prev, irregular = irregular, (2 * n + 1) * irregular / x - prev


def angular(n, mu):
    # pi_n=P'_n, tau_n=d/d(theta) (sin(theta) P'_n).
    c = np.zeros(n + 1, dtype=REAL)
    for j in range(n // 2 + 1):
        c[n - 2 * j] = REAL((-1) ** j * math.comb(n, j) * math.comb(2 * n - 2 * j, n)) / 2**n
    poly = np.polynomial.polynomial
    d = poly.polyval(mu, poly.polyder(c))
    dd = poly.polyval(mu, poly.polyder(c, 2))
    return d, mu * d - (1 - mu**2) * dd


def amplitudes(f, mu):
    wavenumber = 2 * PI / C * np.array(f, dtype=REAL)
    s = np.zeros((len(f), 2, len(mu)), dtype=np.clongdouble)
    summed = np.zeros(len(f), dtype=REAL)
    for n, a, b in radial(f):
        u, v = angular(n, mu)
        factor = REAL(2 * n + 1) / (n * (n + 1))
        for j, (c, d) in enumerate(((a, b), (b, a))):
            s[:, j, :] += factor * (c[:, None] * u + d[:, None] * v)
        summed += (2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2)
        if n == 16:
            partial = s.copy()
    total = 2 * PI * summed / wavenumber**2
    change = np.max(abs(partial - s), axis=(1, 2)) / np.max(abs(s), axis=(1, 2))
    return s, 4 * PI / wavenumber**2, total, change


@lru_cache(maxsize=32)
def reference(f, axes, directions):
    d = np.asarray(directions, dtype=REAL)
    incident, electric = np.asarray(axes, dtype=REAL)
    np.testing.assert_allclose(
        [incident @ incident, electric @ electric, incident @ electric],
        [1, 1, 0],
        atol=2e-13,
        rtol=0,
    )
    np.testing.assert_allclose((d * d).sum(axis=1), 1, rtol=0, atol=2e-13)
    cosine = np.clip(d @ incident, -1, 1)
    transverse = d @ np.cross(incident, electric)
    parallel = d @ electric
    power = transverse**2 + parallel**2
    fraction = np.divide(parallel**2, power, out=np.zeros_like(power), where=power > 1e-22)
    nodes, w = np.polynomial.legendre.leggauss(64)
    mu = np.r_[REAL(1), REAL(-1), nodes, cosine]
    s, scale, total, trunc = amplitudes(f, mu)
    cuts = scale[:, None, None] * abs(s) ** 2
    forward = -scale * s[:, 0, 0].real
    integral = (cuts[:, :, 2:66] @ w).sum(axis=1) / 4
    ends = abs(cuts[:, 0, :2] - cuts[:, 1, :2]).max(axis=1) / total
    changes = dict(
        optical=abs(forward / total - 1),
        quadrature_error=abs(integral / total - 1),
        endpoint=ends,
        tail=trunc,
    )
    for name, x in changes.items():
        if not np.all(x < 1e-12):
            raise ArithmeticError(f"{name} failed {x.max()}")
    pattern = (1 - fraction) * cuts[:, 0, 66:] + fraction * cuts[:, 1, 66:]
    return (
        pattern.astype(float),
        total.astype(float),
        {k: v.astype(float) for k, v in changes.items()},
    )


def unpack(path, name, info):
    raw = path / name
    if hashlib.sha256(raw.read_bytes()).hexdigest() != info["sha256"][name]:
        raise ValueError(f"Changed file {raw}")
    with np.load(raw, allow_pickle=False) as data:
        return dict(data)


def measure(path, info, control):
    field = unpack(path, "fields.npz", info)
    case = info["case"]
    f = field["freq"]
    directions = field["directions"]
    n = len(field["weights"])
    if (
        case["target"] != "pec"
        or not field["valid"].all()
        or n != 2 * case["quadrature"] ** 2
        or len(directions) != 122 + n
    ):
        raise ValueError("Incomplete PEC sample")
    weights = field["weights"] / (4 * np.pi)
    np.testing.assert_allclose(weights.sum(), 1, atol=2e-15, rtol=0)
    truth, area, checks = reference(
        tuple(f), tuple(map(tuple, field["axes"])), tuple(map(tuple, directions))
    )
    saved = field["mie"].reshape(len(f), 122)
    diff = np.linalg.norm(truth[:, :122] - saved, axis=1) / np.linalg.norm(saved, axis=1)
    if not np.all(diff < 1e-9):
        raise ArithmeticError(f"Reference disagreement in {path} {diff.max()}")
    check = np.abs((truth[:, 122:] @ weights) / area - 1)
    if "prefixes.npz" in info["sha256"]:
        samples = unpack(path, "prefixes.npz", info)
        factors = samples["factor"]
    else:
        factors = [case["record"]]
        samples = {k: field[k][None] for k in ("far", "incident", "rcs")}

    # The first 122 directions are the two unweighted cuts. Use the
    # remaining directions exactly once in the solid-angle integrals.
    src = (abs(samples["incident"]) ** 2).sum(axis=-1)
    if not np.all((src > 0) & (src >= 1e-4 * src.max(axis=1, keepdims=True))):
        raise ArithmeticError("Invalid incident power")
    rcs = 4 * np.pi * (abs(samples["far"]) ** 2).sum(axis=-1) / src[:, :, None]
    np.testing.assert_allclose(rcs, samples["rcs"], rtol=2e-12, atol=1e-28)
    if not np.isfinite(rcs).all():
        raise ArithmeticError("Nonfinite pattern")
    squared = (rcs - truth) ** 2
    solid = np.sqrt((squared[:, :, 122:] @ weights) / (truth[:, 122:] ** 2 @ weights))
    cuts = np.sqrt(squared[:, :, :122].sum(axis=2) / (truth[:, :122] ** 2).sum(axis=1))
    rows = []
    for i, factor in enumerate(factors):
        rows.append(
            pd.DataFrame(
                dict(
                    batch=path.parent.name,
                    run=path.name,
                    order=case["order"],
                    target=case["target"],
                    band=case["band"],
                    direction=case["direction"],
                    psi=case["psi"],
                    control=control,
                    record=factor,
                    pml=case["pml"],
                    quadrature=case["quadrature"],
                    n=info["n"],
                    frequency_hz=f,
                    error_cuts=cuts[i],
                    error_solid=solid[i],
                    total_m2=rcs[i, :, 122:] @ weights,
                    mie_m2=area,
                    sampled_mie_error=check,
                    cut_reference_error=diff,
                    **checks,
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def check_repetition(root, folder, key, info):
    """Repeat only the angular quadrature. Check the original incident and cut fields."""
    case = info["case"]
    size = case["quadrature"]
    previous = "spheres" if case["band"] == "stock" else f"p{case['order']}-controls"
    name = key.replace(f"-q{size}-", "-q12-")
    path = root / previous / name
    source = json.loads((path / "result.json").read_text())
    if source["case"] != dict(case, quadrature=12):
        raise ValueError(f"Missing q=12 control for {key}")
    for item in ("steps", "dt", "n", "fine_dt", "method", "mesh", "mesh_file_sha256"):
        if info[item] != source[item]:
            raise ValueError(f"Changed {item} in {key}")
    old = unpack(path, "fields.npz", source)
    new = unpack(folder / key, "fields.npz", info)
    for item in ("positions", "freq", "axes", "mie"):
        np.testing.assert_array_equal(new[item], old[item])
    for item in ("probes", "far", "incident"):
        a, b = new[item], old[item]
        if item == "far":
            a, b = a[:, :122], b[:, :122]
        if np.linalg.norm(a - b) > 1e-11 * np.linalg.norm(b):
            raise ArithmeticError(f"Repeated {item} failed for {key}")


def convergence(frame):
    """Compare the same linear angular norm at each quadrature resolution."""
    small = frame.query(
        "batch in ['p2-controls','p3-controls'] or (batch=='spheres' and band=='stock')"
    )
    dense = frame.query("batch in ['angles-p2','angles-p3']")
    selected = pd.concat([small, dense], ignore_index=True).query("control in ['none','three-row']")
    keys = ["order", "band", "direction", "psi", "frequency_hz", "control"]
    wide = selected.pivot(index=keys, columns="quadrature", values="error_solid")
    if wide.shape != (86, 3) or wide.isna().any().any() or set(wide.columns) != {12, 24, 36}:
        raise ValueError("Incomplete angular repetitions")
    cuts = selected.pivot(index=keys, columns="quadrature", values="error_cuts")
    for q in [24, 36]:
        np.testing.assert_allclose(cuts[q], cuts[12], rtol=1e-10, atol=1e-13)
    wide = wide.rename(columns=lambda n: f"q{n}")
    wide["cuts"] = cuts[12]
    wide["change_12_to_24"] = wide.q24 - wide.q12
    wide["change_24_to_36"] = wide.q36 - wide.q24
    return wide.reset_index()


def batches(root, names):
    rows = []
    for name in names:
        folder = root / name
        manifest = json.loads((folder / "manifest.json").read_text())
        if (
            manifest["status"] != "complete"
            or manifest["failed"]
            or (manifest["jobs"].keys() != manifest["completed"].keys())
        ):
            raise ValueError(f"Incomplete batch {name}")

        for key, info in manifest["completed"].items():
            if info["case"]["target"] != "pec":
                continue
            job = manifest["jobs"][key]
            if job["case"] != info["case"] or job["method"] != info["method"]:
                raise ValueError("Mismatched run identifier")
            if name in ("angles-p2", "angles-p3"):
                check_repetition(root, folder, key, info)
            rows.append(measure(folder / key, info, job.get("control", info["method"])))
        print("Checked", name, flush=True)
    frame = pd.concat(rows, ignore_index=True)
    if not np.isfinite(frame.select_dtypes("number")).all().all():
        raise ArithmeticError("Nonfinite angular results")
    return frame


def summarize(frame):
    key = [
        "batch",
        "run",
        "band",
        "order",
        "direction",
        "psi",
        "pml",
        "quadrature",
        "record",
        "control",
        "n",
    ]

    def rms(x):
        return np.sqrt(np.mean(x**2))

    table = frame.groupby(key, as_index=False).agg(
        samples=("frequency_hz", "size"),
        rms_cuts=("error_cuts", rms),
        rms_solid=("error_solid", rms),
        worst_cuts=("error_cuts", "max"),
        worst_solid=("error_solid", "max"),
    )
    main = frame.query("batch=='spheres' and band=='coarse' and record==1 and pml==8")
    check = main.pivot(
        index=["control", "direction", "frequency_hz"], columns="quadrature", values="error_solid"
    )
    if check.shape != (12, 2) or check.isna().any().any():
        raise ValueError("Missing quadrature sensitivity runs")
    print("Largest quadrature change", abs(check[12] - check[18]).max())
    print(
        "Reference checks",
        frame[
            [
                "cut_reference_error",
                "optical",
                "endpoint",
                "quadrature_error",
                "tail",
                "sampled_mie_error",
            ]
        ].max(),
    )
    return table


def plot(table, dest):
    """Compare the paired shifts without pooling angle or polarization."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), sharey=True)
    fig.subplots_adjust(left=0.178, right=0.96, top=0.72, bottom=0.17, wspace=0.13)
    heading(
        fig,
        "Full angular coverage reduces the apparent axial gain",
        "Coarse PEC sphere, 5 mm host. Negative values favor three rows. Each point combines three frequencies.",
        left=0.048,
    )
    labels = [(a, psi) for a in ("axial", "face", "body") for psi in (90, 0)]
    y = np.array([6, 5, 3.5, 2.5, 1, 0])
    for ax, order in zip(axes, (2, 3), strict=True):
        if f"angles-p{order}" in table.batch.values:
            rows = table[
                (table.batch == f"angles-p{order}")
                & (table.quadrature == 36)
                & (table.band == "coarse")
            ]
        else:
            rows = table[
                (table.batch == f"p{order}-controls") & table.control.isin(["none", "three-row"])
            ]
        data = rows.pivot(
            index=["direction", "psi"], columns="control", values=["rms_cuts", "rms_solid"]
        ).loc[labels]
        if data.shape != (6, 4) or data.isna().any().any():
            raise ValueError("Missing coarse pairs")
        for key, offset, color, marker, label in (
            ("rms_cuts", 0.14, BLUE, "o", "Two cuts"),
            ("rms_solid", -0.14, ORANGE, "s", "Solid angle"),
        ):
            change = 100 * (data[key, "three-row"] - data[key, "none"])
            ax.hlines(y + offset, 0, change, color=color, lw=1.6)
            ax.plot(change, y + offset, marker, ms=5, label=label, color=color)
        ax.set_yticks(y, [f"{a.capitalize()}    {psi}°" for a, psi in labels])
        ax.tick_params(axis="y", length=0, pad=8)
        ax.axvline(0, lw=1, color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.55, 6.55)
        ax.set_title(f"P{order}", loc="left")
        ax.set_xticks([-12, -8, -4, 0, 4])
        ax.set_xlim(-14.5, 4.7)
    fig.legend(
        *axes[1].get_legend_handles_labels(),
        ncols=2,
        loc="upper right",
        bbox_to_anchor=(0.964, 0.79),
    )
    fig.text(
        0.57, 0.052, "Change in relative RMS error with three rows (percentage points)", ha="center"
    )
    save(fig, dest, "solid_angle")


def report(root, dest, coarse=COARSE, base_only=False):
    names = BASE if base_only else (*BASE, *EXTRAS, *coarse, "angles-p2", "angles-p3")
    frame = batches(root, names)
    summary = summarize(frame)
    dest.mkdir(parents=True, exist_ok=True)
    if not base_only:
        changes = convergence(frame)
        changes.to_csv(dest / "solid_angle_convergence.csv", index=False)
        print("Largest change from q=24 to q=36", changes.change_24_to_36.abs().max())
    frame.to_csv(
        dest / "solid_angle.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    summary.to_csv(dest / "solid_angle_summary.csv", index=False)
    plot(summary, dest)
    print(
        len(frame), "frequency records from", len(summary), "patterns across", len(names), "batches"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--coarse", nargs="+", default=COARSE, help="Directories with coarse prefix controls"
    )
    parser.add_argument(
        "--base-only", action="store_true", help="Use only the initial PEC runs and stock prefixes"
    )
    args = parser.parse_args()
    report(args.root, args.dest, args.coarse, args.base_only)


if __name__ == "__main__":
    main()
