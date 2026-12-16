"""Independent, time-periodic discrete strip test.

Solve the n staggered shears directly in time. Only the radiation boundary
(the projected semi-infinite DG lattice G) is shared with the modal reference.
Keep the normal Yee fields as unknowns. The left characteristic and the DG
radiation boundary remove the need for a pulse gate or a finite back wall.
"""

import numpy as np


def fine_period(wave, rows, alpha, radiation, gram):
    """Return the two-column slow readout and all effective fine trace samples.

    Time zero here is the exchange midpoint. The two half impulses at this
    time have sum T cos(w T / 2) and half-difference i T sin(w T / 2) / 2.
    For input f the magnetic impulse is (J + alpha F_edge / (M sqrt(C))) f.
    Its second term is equivalent to an extra electric drive at sample zero.
    """
    n = len(radiation)
    c, m, r, _ = rows[0]
    t, w, q = wave.t, wave.wc, wave.q
    h, z = t / n, np.exp(-1j * w * t)
    ct = np.cos(w * t / 2)
    te = np.diag([0.0, 1.0])
    identity = np.eye(2)
    # Quasiperiodic Fourier interpolation from integer to half-integer
    # time samples of the DG magnetic load. No condensed Verlet resolvent.
    phi = (w * t + 2 * np.pi * np.arange(n)) / n
    samples = np.arange(n)
    analysis = np.exp(1j * np.outer(phi, samples)) / n
    synth = np.exp(-1j * np.outer(samples + 0.5, phi))
    load = np.einsum("kl,lab,lj->kajb", synth, radiation, analysis, optimize=True).reshape(
        2 * n, 2 * n
    )

    # Integrate y[i+1/2] - y[i-1/2] = rhs[i] with y[n-1/2] = z y[-1/2].
    integral = np.kron(np.tri(n) + 1 / (z - 1), identity)
    difference = np.eye(n, k=1, dtype=complex) - np.eye(n)
    difference[-1, 0] = z
    derivative = np.kron(difference, identity) / h
    impulse = np.zeros((2 * n, 2), complex)
    impulse[:2] = t * ct / m * identity
    extra = alpha * impulse / (c * h)
    stiffness = identity / m + r * q**2 * te
    magnetic = -h * integral @ np.kron(np.eye(n), stiffness) - load
    # c de/dt is the oriented H_t minus the normal and DG currents.
    edge = np.linalg.solve(c * derivative - magnetic, integral @ impulse + magnetic @ extra)
    drive = edge + extra
    tangential = integral @ (impulse - h / m * drive)
    rate = derivative @ edge
    # Filter the synchronized readout with the mass adjoint of the kick.
    read = tangential - alpha / m * rate
    norm = (
        identity / m
        - 2 * alpha / (m * m * c) * identity
        + alpha**2 / (m * m * c * c) * (stiffness + gram)
    )
    center = (read[0:2] + read[-2:] / z) / 2 + 0.5j * t * np.sin(w * t / 2) * norm
    # Keep the infinitesimal regularizer inside the DG port only.
    center *= (2 * np.sin(w * t / 2) / t) / wave.omega
    drive *= np.cos(wave.w * t / 2) / ct
    return center, drive.reshape(n, 2, 2)


def _solve(wave, rows, port, length):
    """Solve the finite strip with two incident unit electric polarizations."""
    if length < 12:
        raise ValueError("The strip needs room for two disjoint probe sets")
    # E_t[j+1], v[j], E_x[j+1/2], and the oriented normal magnetic
    # current at j+1. Distances grow away from the join into the host.
    x, q, t, w = wave.x, wave.q, wave.t, wave.w
    coeff = np.ones((length + 1, 4))
    coeff[: len(rows)] = rows
    c, m, r, b = coeff.T
    adm = np.diag(wave.admittance)
    # The step differences include the E/H temporal half-step explicitly.
    z = np.exp(-1j * w * t)
    dt_e = (z - 1) / (t * np.exp(-0.5j * w * t))
    dt_h = (1 - 1 / z) * np.exp(-0.5j * w * t) / t
    state = np.eye(6 * length, dtype=complex).reshape(length, 6, -1)
    e, v = state[:, :2], state[:, 2:4]
    ex, hn = state[:, 4:5], state[:, 5:]
    tm, te = np.eye(2)[:, :, None]
    eq = np.empty_like(state)
    eq[:-1, :2] = dt_e * c[1:-1, None, None] * e[:-1] - v[1:] + v[:-1] + 1j * q * te * hn[:-1]
    eq[:, 4:5] = dt_e * ex - 1j * q * b[:-1, None, None] * v[:, 0:1]
    eq[:, 5:] = dt_h * hn + 1j * q * r[1:, None, None] * e[:, 1:2]
    eq[1:, 2:4] = dt_h * m[1:-1, None, None] * v[1:] - e[1:] + e[:-1] - 1j * q * tm * ex[1:]
    if port is None:
        # Exact continuation into a uniform Yee lattice to the right.
        eq[0, 2:4] = v[0] - np.exp(0.5j * x) * adm @ e[0]
    else:
        eq[0, 2:4] = v[0] - port @ (e[0] + 1j * q * tm * ex[0])
    # Inject the incoming characteristic at the far left and pass the outgoing one.
    eq[-1, :2] = v[-1] + np.exp(-0.5j * x) * adm @ e[-1]
    rhs = np.zeros((length, 6, 2), complex)
    rhs[-1, :2] = 2 * np.cos(x / 2) * np.exp(-1j * length * x) * adm
    result = np.linalg.solve(eq.reshape(6 * length, -1), rhs.reshape(-1, 2)).reshape(length, 6, 2)
    return result


def _fit(wave, solution, probes):
    """Fit E and H together after removing their transverse and time offsets."""
    planes = np.asarray(probes)
    x = wave.x
    e, v = solution[planes - 1, :2], solution[planes - 1, 2:4]
    # Ey, Ez live at transverse half offsets. The oriented pair Hz,-Hy
    # shares them and also lives at half a step in time.
    offsets = np.diag(np.exp(0.5j * np.array([wave.ky, wave.kz]))) @ wave.basis
    phase = np.exp(-0.5j * wave.w * wave.t)
    electric = offsets @ e
    magnetic = phase * offsets @ v
    k = np.array([-1j * x, 1j * x])
    ephasor = np.exp(planes[:, None] * k)
    hphasor = np.exp((planes[:, None] - 0.5) * k) * [1, -1]
    hscale = offsets @ np.diag(wave.admittance)
    design = np.vstack([np.kron(ephasor, offsets), phase * np.kron(hphasor, hscale)])
    data = np.vstack((electric.reshape(-1, 2), magnetic.reshape(-1, 2)))
    fit, _, rank, singular = np.linalg.lstsq(design, data, rcond=None)
    if rank != 4 or np.linalg.svd(fit[:2], compute_uv=False).min() < 1e-9:
        raise ValueError("Ill-conditioned incident strip signal")
    gain = np.sqrt(wave.admittance)
    reflected = fit[2:] @ np.linalg.inv(fit[:2])
    residual = np.linalg.norm(design @ fit - data) / np.linalg.norm(data)
    return gain[:, None] * reflected / gain[None, :], residual, singular[0] / singular[-1]


def measure(wave, rows, port=None, samples=None):
    """Move the probes and source boundary and compare the inferred reflection."""
    solutions = [_solve(wave, rows, port, length) for length in (16, 32)]
    reflection, residual, cond = _fit(wave, solutions[0], range(4, 9))
    moved = _fit(wave, solutions[0], range(10, 15))[0]
    farther = _fit(wave, solutions[1], range(4, 9))[0]
    checks = dict(
        fit_residual=residual,
        fit_condition=cond,
        moved_probes=float(abs(moved - reflection).max()),
        moved_boundary=float(abs(farther - reflection).max()),
    )
    if port is None:
        return reflection, checks
    solution = solutions[0]
    forcing = solution[0, :2].copy()
    forcing[0] += 1j * wave.q * solution[0, 4]
    trace = samples @ forcing
    n = len(trace)

    def analyze(record):
        # Demodulate the Bloch phase in time before the fine-clock DFT.
        demod = np.exp(1j * wave.wc * wave.t * np.arange(len(record)) / n)
        return np.fft.ifft(record * demod[:, None, None], axis=0)

    spectrum = analyze(trace)
    twice = analyze(np.concatenate((trace, np.exp(-1j * wave.wc * wave.t) * trace)))
    checks["period_extension_error"] = float(
        max(abs(twice[::2] - spectrum).max(), abs(twice[1::2]).max())
    )
    return reflection, spectrum, checks, trace
