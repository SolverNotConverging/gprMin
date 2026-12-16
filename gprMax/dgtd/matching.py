"""Positive Yee storage weights for the experimental three-row DGTD interface."""

import numpy as np

# Frozen smaller_diagonal.coeff from runs/dgtd_interface_matching/joint.json.
# Columns are C, M, R, B. The fit stopped at the evaluation budget.
REFERENCE = np.array(
    [
        [0.34700534848948417, 0.8245175576237593, 0.2171065236199507, 0.8396393173893671],
        [1.122532915572518, 1.142846094923188, 1.2138461562143386, 1.111082546008133],
        [1.0983799096974047, 1.0326363474530529, 1.0690473201657105, 1.0492781366025],
    ]
)
REFERENCE.setflags(write=False)
# Full-step spatial fit from runs/dgtd_spatial/fit.json.
SPATIAL = np.array(
    [
        [0.46391795713409417, 1.0074711594489516, 0.38622464618764013, 1.0119026237969169],
        [1.157248097689884, 1.022403134721254, 1.1963088579975614, 1.0071809955170015],
        [0.9317785733165814, 0.9701257058297943, 0.9174664958147986, 0.9809163806860816],
    ]
)
SPATIAL.setflags(write=False)
WHITNEY = np.ones_like(REFERENCE)
WHITNEY[0, ::2] = 0.5
WHITNEY.setflags(write=False)
EXCHANGE_SCALE = 1 / 16


def automatic_profile(integrator, cubic, courant, medium):
    """Select a calibrated profile before checking the three-row footprint."""
    if integrator != "verlet":
        return "none", "matching requires uniform Verlet"
    if not cubic:
        return "none", "matching requires cubic Yee cells"
    if not np.isclose(courant, 1.0, rtol=1e-12, atol=0):
        return "none", "host step differs from full Courant"
    if medium.er != 1 or medium.mr != 1:
        return "none", "no calibration for this exterior material"
    return "spatial-only", "full Courant with a vacuum exterior"


_REFERENCE_T = 1 / np.sqrt(3)
_REFERENCE_H = _REFERENCE_T / 120
# The fit's first free parameter is the offset in C0 before adding A2/M0.
_REFERENCE_A2 = (REFERENCE[0, 0] - 0.5 - (-0.22091282526992292)) * REFERENCE[0, 1]
_REFERENCE_B2 = _REFERENCE_A2 + (_REFERENCE_T**2 - _REFERENCE_H**2) / 24


def exchange_weight(bound, dt):
    """Ramped, capped slow exchange (squared time), before profile scaling."""
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("Invalid DGTD subgrid interface frequency bound")
    ratio = bound * dt**2 / np.pi**2
    if ratio <= 1:
        return 0.0
    # Zero endpoint slopes across the first 25% above squared Nyquist.
    u = min(1.0, 4 * (ratio - 1))
    return u * u * (3 - 2 * u) * min((dt / (2 * np.pi)) ** 2, 1 / bound)


def clock_rows(t, n, alpha):
    """Adjust only C0 and C1 for dimensionless host step t and n fine steps."""
    h = t / n
    a2 = t**2 / 6 + h**2 / 12 + 2 * alpha
    b2 = 5 * t**2 / 24 + h**2 / 24 + 2 * alpha
    m = REFERENCE[0, 1]
    delta = (_REFERENCE_B2 - b2) / (2 * m)
    rows = REFERENCE.copy()
    rows[0, 0] += (a2 - _REFERENCE_A2) / m + delta
    rows[1, 0] -= delta
    if not np.isfinite(rows).all() or rows.min() <= 0:
        raise ValueError("Invalid three-row Yee storage weights")
    return rows
