"""Shared stopping policy and checkpoint history for FDTD and DGTD."""

import logging
import math
from contextlib import contextmanager
from dataclasses import dataclass
from statistics import median
from threading import Event, Thread
from time import perf_counter

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_DFT_TOLERANCE = 1e-2
DEFAULT_ENERGY_DB = -30


@dataclass(frozen=True)
class Convergence:
    """Stop a standalone FDTD or DGTD transient once energy and complex spectra settle.

    Add Convergence to a Scene for either method. Supplying the same policy
    through DGTDSolver remains available for a DG-only configuration.
    TimeWindow is always the upper bound. Frequencies are in Hz, interval
    and min_time in seconds. Both tolerances must hold for consecutive checks.
    dft_tolerance is a fractional change in the complex DFT (default 1%).
    energy_db is the energy level relative to the sampled peak (default −30 dB).
    """

    dft_tolerance: float = DEFAULT_DFT_TOLERANCE
    energy_db: float = DEFAULT_ENERGY_DB
    interval: float | None = None
    consecutive: int = 3
    min_time: float = 0.0
    frequencies: tuple[float, ...] = ()

    @property
    def energy_tolerance(self):
        """Linear energy ratio used by the CPU and GPU stopping checks."""
        return 10.0 ** (self.energy_db / 10.0)

    def __post_init__(self):
        if not 0 < self.dft_tolerance < 1:
            raise ValueError("dft_tolerance must be a fraction between zero and one")
        if not math.isfinite(self.energy_db) or self.energy_db >= 0:
            raise ValueError("energy_db must be a finite negative value in dB")
        if not 0 < self.energy_tolerance < 1:
            raise ValueError("energy_db is outside the representable range")
        if self.interval is not None and not (np.isfinite(self.interval) and self.interval > 0):
            raise ValueError("Convergence interval must be positive seconds")
        if not np.isfinite(self.min_time) or self.min_time < 0:
            raise ValueError("Convergence min_time must be nonnegative seconds")
        if (
            isinstance(self.consecutive, bool)
            or not isinstance(self.consecutive, (int, np.integer))
            or self.consecutive < 1
        ):
            raise ValueError("Convergence consecutive must be a positive integer")
        f = np.asarray(self.frequencies, dtype=float)
        if f.ndim != 1 or not np.isfinite(f).all() or np.any(f <= 0):
            raise ValueError("Convergence frequencies must be positive frequencies in Hz")
        object.__setattr__(self, "frequencies", tuple(np.unique(f).tolist()))


def _relative_change(norm, previous_norm, difference):
    # Each channel has its own floor at spectral nulls.
    scale = np.maximum(norm, previous_norm)
    floor = np.maximum(1e-12 * scale.max(axis=0), np.finfo(float).tiny)
    return float(np.max(difference / np.maximum(scale, floor)))


class TransientMonitor:
    """Compare independent cumulative spectra and residual energy at each check.

    Solvers supply energy(fields) and spectra(i). Each spectrum has axes
    frequency, channel, component and must remain valid for the next check.
    """

    def device_norms(self):
        """Optional accelerator reductions of current, previous and delta norms."""
        return ()

    def check(self, i, fields):
        energy = self.energy(fields)
        if not np.isfinite(energy):
            raise FloatingPointError("Nonfinite field energy during convergence check")
        self.peak_energy = max(self.peak_energy, energy)
        residual = energy / self.peak_energy if self.peak_energy else 1.0
        change, excited = 0.0, False
        for key, current in self.spectra(i):
            if not np.isfinite(current).all():
                raise FloatingPointError("Nonfinite spectrum during convergence check")
            old = self.previous.get(key)
            norm = np.linalg.norm(current, axis=-1)
            excited |= bool(norm.any())
            if old is None:
                change = np.inf
            else:
                delta = np.linalg.norm(current - old, axis=-1)
                change = max(change, _relative_change(norm, np.linalg.norm(old, axis=-1), delta))
            self.previous[key] = current
        for norm, old_norm, delta, first in self.device_norms():
            excited |= bool(norm.any())
            if first:
                change = np.inf
            else:
                change = max(change, _relative_change(norm, old_norm, delta))

        passed = (
            self.start * self.dt >= self.eligible
            and excited
            and self.peak_energy > 0
            and residual <= self.spec.energy_tolerance
            and change <= self.spec.dft_tolerance
        )
        self.streak = self.streak + 1 if passed else 0
        self.history.append((i * self.dt, energy, residual, change, self.streak))
        self.start = i
        return self.streak >= self.spec.consecutive

    def write(self, group, steps, count, converged):
        group.attrs.update(
            reason="converged" if converged else "time_window",
            requested_samples=steps,
            completed_samples=count,
            eligible_after_s=self.eligible,
            check_interval_s=self.stride * self.dt,
            consecutive=self.spec.consecutive,
            energy_db=self.spec.energy_db,
            energy_tolerance=self.spec.energy_tolerance,
            dft_tolerance=self.spec.dft_tolerance,
        )
        group["frequencies_Hz"] = self.frequencies
        names = ("time_s", "field_energy_J", "relative_energy", "relative_dft_change", "consecutive_passes")
        for j, name in enumerate(names):
            group[name] = np.asarray([row[j] for row in self.history])


def energy_level_db(relative_energy):
    """Energy in dB relative to its sampled peak."""
    return 10 * math.log10(relative_energy) if relative_energy > 0 else -math.inf


def _checkpoint_text(row, required, *, compact=False):
    """Show the same relative quantities as the HDF5 convergence history."""
    _, _, residual, change, streak = row
    dft = "pending" if not math.isfinite(change) else f"{change:.2e}"
    db = f"{energy_level_db(residual):.1f}"
    if compact:
        return f"DFT {dft} E {db} dB {streak}/{required}"
    return f"DFT {dft}, energy {db} dB, passes {streak}/{required}"


def _checks_remaining(rows, spec, eligible):
    """Forecast the next passing streak from up to six regularly spaced checks."""
    if not rows or rows[-1][0] < eligible:
        return None
    streak = rows[-1][-1]
    if streak:
        return max(0, spec.consecutive - streak)

    first_pass = 0
    for column, tolerance in ((2, spec.energy_tolerance), (3, spec.dft_tolerance)):
        if rows[-1][column] <= tolerance:
            continue
        # A median of pairwise log slopes resists isolated spectral nulls.
        # Keep the original check indices when omitting zero or undefined values.
        points = [
            (i, math.log(row[column]) - math.log(tolerance))
            for i, row in enumerate(rows)
            if row[0] >= eligible and 0 < row[column] < math.inf
        ]
        if len(points) < 4 or points[-1][0] != len(rows) - 1:
            return None
        slopes = [(y - z) / (i - j) for k, (i, y) in enumerate(points) for j, z in points[:k]]
        slope = median(slopes)
        if slope >= 0 or sum(s < 0 for s in slopes) * 3 < 2 * len(slopes):
            return None
        last, level = points[-1]
        fitted = median(y + slope * (last - i) for i, y in points)
        crossing = max(level, fitted) / -slope
        if not math.isfinite(crossing):
            return None
        first_pass = max(first_pass, 1, math.ceil(crossing - 1e-12))
    # With both ratios below tolerance but no pass, another guard is active.
    return first_pass + spec.consecutive - 1 if first_pass else None


def _remaining_time(monitor, rows, completed, total, elapsed, *, initial_sample):
    """Convert a forecast on the check clock to wall time on the progress clock."""
    from tqdm import tqdm

    if not completed or completed >= total:
        return ""
    target = total
    checks = _checks_remaining(rows, monitor.spec, monitor.eligible)
    if checks is not None:
        last = round(rows[-1][0] / monitor.dt) + int(initial_sample)
        forecast = last + checks * monitor.stride
        if completed < forecast < total:
            target = forecast
    seconds = math.ceil((target - completed) * elapsed / completed)
    label = "ETA" if target < total else "window"
    return f"{label} ~{tqdm.format_interval(seconds)}"


@contextmanager
def convergence_progress(monitor, bar, solver):
    """Keep terminal I/O off the time-stepping thread.

    The solver appends immutable CPU scalars to history after its normal
    stopping check. Only the reporter draws the bar. Slow terminals can
    skip intermediate frames without delaying the solver or losing history.
    """
    if monitor is None:
        yield bar.update if bar is not None else None
        return

    if bar is None:
        # gprMax sets log levels on individual console and file handlers.
        handlers = logging.getLogger("gprMax").handlers
        if not logger.isEnabledFor(logging.INFO) or (handlers and all(h.level > logging.INFO for h in handlers)):
            yield None
            return
    compact = bar is not None and bar.ncols is not None and bar.ncols < 120
    if bar is not None:
        # Replace tqdm's fixed-window ETA so only one estimate is visible.
        bar.bar_format = "{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}{postfix}"
        if not compact:
            bar.bar_format += " [{elapsed}, {rate_fmt}]"

    history, required = monitor.history, monitor.spec.consecutive
    done = Event()
    completed = 0
    started = perf_counter()

    def advance():
        nonlocal completed
        completed += 1

    def display():
        shown = 0
        while True:
            final = done.wait(0.1)
            end = len(history)
            if bar is not None:
                count = completed
                if count > bar.n or end > shown:
                    rows = history[max(0, end - 6):end]
                    text = _checkpoint_text(rows[-1], required, compact=compact) if rows else ""
                    eta = _remaining_time(
                        monitor, rows, count, bar.total, perf_counter() - started,
                        initial_sample=solver == "DGTD",
                    )
                    bar.set_postfix_str(" ".join(filter(None, (text, eta))), refresh=False)
                    bar.update(count - bar.n)
            else:
                for index in range(shown, end):
                    row = history[index]
                    logger.info(
                        "%s convergence at t=%.6g s, %s", solver, row[0], _checkpoint_text(row, required)
                    )
            shown = end
            if final:
                return

    worker = Thread(target=display, name=f"{solver} convergence display")
    worker.start()
    try:
        yield advance if bar is not None else None
    finally:
        done.set()
        worker.join()
        if bar is not None and history and history[-1][-1] >= required:
            bar.total = bar.n
            text = _checkpoint_text(history[-1], required, compact=compact)
            bar.set_postfix_str("converged, " + text, refresh=False)
