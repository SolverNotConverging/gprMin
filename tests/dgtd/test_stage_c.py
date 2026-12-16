"""Small checks for the full-step validation drivers. No campaign data required."""

import numpy as np
import pytest
from scipy.constants import c

from gprMax.dgtd.matching import SPATIAL, WHITNEY
from testing.dgtd.interface_matching import (
    cost,
    material_box,
    material_sweep,
    mesh_convergence as mc,
    modal,
    scatter_batch,
)

pytestmark = pytest.mark.unit


def test_material_plan_keeps_global_courant_and_local_wavelength():
    cases = list(material_sweep.plan())
    assert len(cases) == len({q["case_id"] for q in cases}) == 117
    for q in cases:
        assert q["global_factor"] == 1
        wave = modal.Wave(dict(q, host_courant_factor=q["local_factor"]))
        assert wave.t * np.sqrt(q["er"]) == pytest.approx(1 / np.sqrt(3))
        assert wave.w * q["host_cpw"] == pytest.approx(2 * np.pi)
        for rows in (WHITNEY, SPATIAL):
            assert modal.clock(wave, rows, 1)[0] == {1: 120, 4: 60, 9: 40}[q["er"]]


def test_box_residual_rejects_weak_or_nonfinite_data():
    uniform = np.ones((3, 4), complex)
    error, power, valid = material_box.residual((1 + 0.25j) * uniform, uniform)
    np.testing.assert_array_equal(error, np.full(3, 0.25))
    assert valid.all() and np.min(power) == 4
    for bad in (0.0, 1e-5, np.nan):
        incident = uniform.copy()
        incident[1] = bad
        with pytest.raises(ArithmeticError):
            material_box.residual(uniform, incident)


@pytest.mark.parametrize("level", [1, 2, 3, 4])
def test_common_coordinates_and_initial_values(level):
    xyz = mc.volume_mesh(level)["vertices"]
    np.testing.assert_allclose([xyz.min(0), xyz.max(0)], np.array([[13] * 3, [15] * 3]) * mc.DX)
    dt = mc.DX / (level * c * np.sqrt(3))
    initial = mc.initial(level)
    assert not initial[10 * level :].any()
    for continuum in (False, True):
        exact = mc.reference(level, [0], dt, continuum=continuum)
        np.testing.assert_allclose(exact[0], initial[tuple(level * mc.PROBES.T)], atol=2e-10)


def test_clearance_reuses_mesh_and_uniform_control(tmp_path):
    jobs = scatter_batch.jobs_for(["clearance"], tmp_path, None, matching="spatial-only")
    assert len(jobs) == 39
    assert sum(j["method"] == "yee" for j in jobs.values()) == 3
    pairs = {}
    for job in jobs.values():
        if job["method"] == "yee":
            continue
        spec = job["case"]
        cmd = job["command"]
        mesh = cmd[cmd.index("--mesh-path") + 1]
        key = (spec["half"], spec["target"])
        assert pairs.setdefault(key, mesh) == mesh
    assert len(set(pairs.values())) == len(pairs) == 6


def test_unreported_cuda_memory_is_missing(monkeypatch):
    monkeypatch.setattr(cost.subprocess, "check_output", lambda *a, **k: "1, [N/A]\n2, 42\n")
    assert cost.device_mib(1) is None
    assert cost.device_mib(2) == 42
    assert cost.device_mib(3) is None
