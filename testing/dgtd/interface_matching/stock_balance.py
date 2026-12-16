"""Separate the host kick and the finite-window residual in the fast electric equation.

Write F for the entire fast Faraday map, G for the return and K = -T² G F,
where T is the host step. Eliminate H between two consecutive Verlet steps.
At every fine index except the host impulse the resulting equation is
n² Δ² x + K x = 0. A transform over the n phases of a tapered host record
has two additional endpoint terms, one at either side of the period seam.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import eye
from scipy.sparse.linalg import spsolve

from gprMax import config
from gprMax.dgtd.backends import OpenMP
from testing.dgtd.subgrid_stability.run_dgtd import _exterior_fractions
from .factorial import control, make_case
from .scatter_batch import label
from .sphere_bounds import rebuild
from .stock_fine import TONE, VARIANTS


class FastElectric:
    """Apply K in physical coordinates. Use independent electric mass factors for norms."""

    def __init__(self, grid, geometry):
        op, self.link = geometry.op, geometry.link
        self.shape = (op.k, op.n, 3)
        self.dt = grid.dt
        self.alpha = self.link.filter_weight / grid.dt**2
        self.volume_dofs = int(np.prod(self.shape))
        self.size = self.volume_dofs + len(self.link.edge_ids)
        self.state, self.rate = np.zeros(op.size), np.zeros(op.size)
        self.trace = np.zeros(self.link.drive.shape[0])
        self.evaluate = OpenMP(1).maxwell(
            op, self.state, self.trace, np.zeros(24 * op.k * op.nf), self.rate
        )
        det = abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
        inverse = op.bulk.inverse_mass(np.arange(op.k))[:, :3]
        # The stock host and all tetrahedra outside the PEC body are vacuum.
        np.testing.assert_allclose(config.e0 * inverse, 1, rtol=1e-12)
        self.volume_root = np.sqrt(det[:, None, None] / inverse[:, None, :])
        self.upper = np.linalg.cholesky(op.ref.mass).T
        self.inverse_upper = np.linalg.inv(self.upper)
        exterior = np.array(_exterior_fractions(grid.Ex.shape, self.link)[0])
        if self.link.storage is not None:
            storage = self.link.storage.e
            np.testing.assert_array_equal(exterior.ravel()[storage.ids], storage.fraction)
            exterior.ravel()[storage.ids] = storage.mass
        mass = config.e0 * np.prod(grid.dl) * exterior.ravel()[self.link.edge_ids]
        if np.any(mass <= 0):
            raise ArithmeticError("Invalid shared edge mass")
        self.edge_root = np.sqrt(mass)

    def _real(self, x):
        """Recover both factors from the live curl and Whitney trace."""
        fields = self.state.reshape(-1, 6)
        rate = self.rate.reshape(-1, 6)
        edge = x[self.volume_dofs :]
        fields[:, :3] = x[: self.volume_dofs].reshape(-1, 3)
        fields[:, 3:] = 0
        self.trace[:] = self.link.drive @ edge
        self.evaluate()
        fields[:, :3] = 0
        fields[:, 3:] = self.dt * rate[:, 3:]
        boundary = self.dt * (self.link.faraday_shared @ edge)
        self.trace.fill(0)
        self.evaluate()
        returned = self.link.feedback @ self.state + self.link.curl @ boundary
        return -self.dt * np.concatenate((rate[:, :3].ravel(), returned))

    def apply(self, x):
        return self._real(x.real) + 1j * self._real(x.imag)

    def weighted(self, x):
        shape = (*x.shape[:-1], *self.shape)
        v = self.upper @ x[..., : self.volume_dofs].reshape(shape)
        vol = (v * self.volume_root).reshape(*x.shape[:-1], -1)
        return np.concatenate((vol, x[..., self.volume_dofs :] * self.edge_root), axis=-1)

    def physical(self, y):
        """Undo the electric mass factor on one vector."""
        if y.shape != (self.size,):
            raise ValueError("Expected one electric vector")
        v = y[: self.volume_dofs].reshape(self.shape) / self.volume_root
        return np.concatenate(
            ((self.inverse_upper @ v).ravel(), y[self.volume_dofs :] / self.edge_root)
        )

    def symmetric(self, y):
        """One product with the real symmetric matrix W K W⁻¹ in electric coordinates."""
        return self.weighted(self._real(self.physical(y)))

    def recover_drive(self, filtered):
        """Use only the shared part, leaving all DG volume channels for a test.

        The unfiltered second difference z acts on shared electric edges alone.
        The filtered response is (I - alpha K)z. Its edge block can be solved
        directly because the measured stock contraction is strictly below one.
        """
        link = self.link
        core = link.curl @ link.faraday_shared
        if self.alpha:
            core += link.feedback @ link.magnetic_lift
        edge = eye(core.shape[0], format="csr") + link.filter_weight * core
        raw = np.zeros_like(filtered)
        raw[self.volume_dofs :] = spsolve(edge, filtered[self.volume_dofs :])
        return raw

    def check(self):
        rng = np.random.default_rng(427)
        x, y = rng.standard_normal((2, self.size))
        np.testing.assert_allclose(self.physical(self.weighted(x)), x, rtol=1e-12, atol=1e-14)
        a = np.vdot(self.weighted(x), self.weighted(self._real(y)))
        b = np.vdot(self.weighted(self._real(x)), self.weighted(y))
        err = abs(a - b) / max(abs(a), abs(b))
        if not err < 5e-11:
            raise ArithmeticError(f"Non-Hermitian mass-scaled fast block {err}")
        return err


def separate(x, kx, tone):
    """Return the signed-frequency stiffness and residuals at phases 1 through n.

    Index zero of x is the principal bin. The remaining bins follow fftfreq
    order. The phase residuals already include 1/n for transforming back.
    """
    n = len(x)
    if n < 6 or n % 2 or kx.shape != x.shape:
        raise ValueError("Need all signed bins from an even clock of at least six steps")
    q = np.rint(np.fft.fftfreq(n) * n).astype(int)
    d = (2 * n * np.sin(np.pi * (tone + q) / n)) ** 2
    residual = kx - d[:, None] * x
    phase = np.roll(np.fft.ifft(residual, axis=0), -1, axis=0)
    # The host kick at j = n/2 contributes with a minus sign at q = -1.
    kick = -phase[n // 2 - 1]
    seams = phase[-1] + phase[0] * np.exp(2j * np.pi / n)
    other = np.delete(phase, [0, n // 2 - 1, n - 1], axis=0)
    return d, residual, kick, seams, other


def analyze(operator, data, dt, n):
    """Check every phase, then quantify the q = -1 term in the electric metric."""
    np.testing.assert_array_equal(data["edge_ids"], operator.link.edge_ids)
    np.testing.assert_array_equal(data["q"], np.rint(np.fft.fftfreq(n) * n))
    np.testing.assert_array_equal([data["dt"], data["n"], data["tone"]], [dt, n, TONE])
    x = np.hstack((data["electric"].reshape(n, -1), data["edge"]))
    if x.shape != (n, operator.size) or not np.isfinite(x).all():
        raise ValueError("Unexpected electric sample dimensions")
    kx = np.stack([operator.apply(row) for row in x])
    d, residual, kick, seams, other = separate(x, kx, TONE * dt)
    raw = operator.recover_drive(kick)
    restored = raw - operator.alpha * operator.apply(raw)
    w = operator.weighted

    def norm(v):
        return np.linalg.norm(w(v))

    scale = norm(d[-1] * x[-1])
    electric, stiffness = w(x[-1]), w(kx[-1])
    mean = np.vdot(electric, stiffness) / np.vdot(electric, electric)
    if abs(mean.imag) > 1e-11 or not 0 < mean.real < 4 * n * n:
        raise ArithmeticError("Invalid Rayleigh quotient")
    lam = mean.real
    freq = n / (np.pi * dt) * np.arcsin(np.sqrt(lam) / (2 * n))
    projection = np.vdot(electric, w(kick)) / np.vdot(electric, w(raw))
    closure = norm(residual[-1] - kick - seams) / scale
    off = norm(other) / norm(residual)
    reconstruction = norm(restored - kick) / norm(kick)
    if max(closure, off, reconstruction) > 1e-8:
        raise ArithmeticError(f"Fine balance failed {closure=} {off=} {reconstruction=}")
    return dict(
        n=n,
        host_dt=dt,
        alpha=operator.alpha,
        mass_symmetry=operator.check(),
        off_phase=off,
        kick_check=reconstruction,
        closure=closure,
        stiffness_target=d[-1],
        rayleigh=lam,
        rayleigh_folded_hz=1 / dt - freq,
        rms_spread=np.linalg.norm(stiffness - lam * electric) / scale,
        relative_residual=norm(residual[-1]) / scale,
        kick_ratio=norm(kick) / scale,
        window_ratio=norm(seams) / scale,
        edge_share=np.linalg.norm(electric[operator.volume_dofs :]) ** 2
        / np.linalg.norm(electric) ** 2,
        filter_at_target=1 - operator.alpha * d[-1],
        unfilt_alignment=abs(np.vdot(electric, w(raw))) / (np.linalg.norm(electric) * norm(raw)),
        projected_filter_real=projection.real,
        projected_filter_imag=projection.imag,
    )


def measure(folder, source, manifest, target, name, dg):
    case = make_case(target, "axial", 90, 2, 8)
    key = label(case) + "-" + name
    info = manifest["completed"][key]
    if manifest["jobs"][key]["control"] != name:
        raise ValueError("Wrong fine control")

    def evaluate(grid, geometry):
        with np.load(source / key / "fine.npz", allow_pickle=False) as data:
            return analyze(FastElectric(grid, geometry), data, grid.dt, info["n"])

    with control(name) as method:
        row = rebuild(folder, source, manifest, case, method, evaluate, name=name, dg_courant=dg)
    row.update(batch=source.name, control=name, dg_courant=dg, mesh_hash=info["mesh"])
    return row


def report(root, work, dest, clocks):
    work.mkdir(parents=True, exist_ok=False)
    rows = []
    groups = [(0.75, "stock-fine", VARIANTS)]
    if clocks:
        groups.extend((dg, f"stock-fine-{dg}", VARIANTS[:2]) for dg in (0.64, 0.54, 0.36))
    for dg, batch, names in groups:
        parent = root / batch
        manifest = json.loads((parent / "manifest.json").read_text())
        if manifest["status"] != "complete" or manifest["failed"]:
            raise ValueError("Incomplete fine controls")
        folder = work / batch
        folder.mkdir()
        for target in ("pec", "ghost"):
            for name in names:
                row = measure(folder, parent, manifest, target, name, dg)
                rows.append(row)
                print(
                    batch,
                    target,
                    name,
                    row["rayleigh_folded_hz"],
                    row["relative_residual"],
                    flush=True,
                )
    data = pd.DataFrame(rows)
    if (
        set(data.target) != {"pec", "ghost"}
        or data.duplicated(["target", "dg_courant", "control"]).any()
    ):
        raise ValueError("Missing or duplicate fine measurements")
    if not np.isfinite(data.select_dtypes("number")).all().all() or any(
        z.mesh_hash.nunique() != 1 for _, z in data.groupby("target")
    ):
        raise ArithmeticError("Invalid balance study or changed mesh")
    dest.mkdir(parents=True, exist_ok=True)
    data.to_csv(dest / "stock_balance.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("work", type=Path, help="Fresh geometry preview folder")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--clocks", action="store_true", help="Include the shorter step controls")
    args = parser.parse_args()
    report(args.root, args.work, args.dest, args.clocks)
