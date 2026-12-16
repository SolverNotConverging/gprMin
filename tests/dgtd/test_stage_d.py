"""Stage D is an opt-in experiment. The production policy remains vacuum only."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.dgtd import coupling, matching, yee_storage
from gprMax.dgtd.matching import SPATIAL, WHITNEY
from testing.dgtd.interface_matching import (
    dielectric_fit as fit,
)
from testing.dgtd.interface_matching import (
    dielectric_maps as maps,
)
from testing.dgtd.interface_matching import (
    dielectric_runtime as runtime,
)
from testing.dgtd.interface_matching import (
    dielectric_score as score,
)
from testing.dgtd.interface_matching import (
    mesh_convergence,
    modal,
    spatial_fit,
)

pytestmark = pytest.mark.unit


def test_design():
    plan = list(maps.plan())
    assert len(plan) == len(set(c["case_id"] for c in plan)) == 384
    for er in (4, 9):
        train = [c for c in plan if c["group"] == "train" and c["er"] == er]
        assert len(train) == 28
        assert all(c["host_cpw"] in (6, 10) and c["phi_deg"] in (0, 45) for c in train)
    for c in plan:
        w = modal.Wave(c)
        assert w.t * np.sqrt(3 * c["er"]) == pytest.approx(1)
        assert c["global_factor"] == 1
        assert modal.clock(w, WHITNEY, 1)[0] == {4: 60, 9: 40}[c["er"]]


@pytest.mark.parametrize("er", [4, 9])
def test_tail_schur(er):
    rows = SPATIAL
    np.testing.assert_allclose(
        fit.margins(rows, 1 / np.sqrt(3)), spatial_fit.margins(rows), atol=2e-7
    )
    # Eliminate a long uniform tail independently, keeping the same first blocks.
    c, m, r, b = np.vstack([rows, np.ones((65, 4))]).T
    k = 12 * er

    def eliminate(diag, off, n):
        j = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
        return np.linalg.eigvalsh(j[:n, :n] - j[:n, n:] @ np.linalg.solve(j[n:, n:], j[n:, :n]))[0]

    h = eliminate(k * m - 8 * b - np.r_[1 / c[1:], 1] - np.r_[0, 1 / c[1:]], 1 / c[1:], 4)
    e = eliminate(k * c[1:] - 8 * r[1:] - 1 / m[1:] - 1 / m[:-1], 1 / m[1:-1], 3)
    np.testing.assert_allclose(fit.margins(rows, 1 / np.sqrt(3 * er)), [h, e], atol=1e-11)


@pytest.mark.parametrize("family", ["fixed", "free"])
def test_interpolants(family):
    table = json.loads(runtime.FITS.read_text())["rows"]
    for law in (score.profile, score.bounded):
        np.testing.assert_array_equal(law(table, 1, family), SPATIAL)
        for er in (4, 9):
            rows = law(table, er, family)
            np.testing.assert_array_equal(rows, table[f"{er}-{family}"])
            if family == "fixed":
                np.testing.assert_array_equal(rows[:, 2], WHITNEY[:, 2])
        for er in np.linspace(1, 16, 101):
            rows = law(table, er, family)
            assert rows.min() > 0
            np.testing.assert_allclose(rows.sum(axis=0)[1:], WHITNEY.sum(axis=0)[1:])
            assert fit.margins(rows, 1 / np.sqrt(3 * er)).min() > 0


def test_isolated_selector():
    medium = SimpleNamespace(er=4, mr=1)
    args = ("verlet", True, 1, medium)
    assert matching.automatic_profile(*args)[0] == "none"
    assert runtime.select(4, *args)[0] == "spatial-only"
    assert runtime.select(9, *args)[0] == "none"
    assert runtime.select(4, "lts", True, 1, medium)[0] == "none"
    assert runtime.select(4, "verlet", False, 1, medium)[0] == "none"
    assert runtime.select(4, "verlet", True, 0.99, medium)[0] == "none"
    with runtime.experiment(4, "free") as rows:
        assert coupling.automatic_profile(*args)[0] == "spatial-only"
        assert yee_storage.SPATIAL is rows
    assert coupling.automatic_profile is matching.automatic_profile
    assert yee_storage.SPATIAL is SPATIAL
    with pytest.raises(ValueError), runtime.experiment(6.25, "free"):
        pass


@pytest.mark.parametrize("continuum", [False, True])
def test_travel_time(continuum):
    # Equal physical propagation distance in vacuum and the slower medium.
    dt = mesh_convergence.DX / (np.sqrt(3) * 299792458)
    ticks = np.arange(2, 200, 2)
    vacuum = mesh_convergence.reference(1, ticks, dt, continuum=continuum)
    dielectric = mesh_convergence.reference(1, ticks, 3 * dt, continuum=continuum, er=9)
    np.testing.assert_allclose(vacuum, dielectric, atol=1e-12)


def test_electric_family_leaves_magnetic_storage_exact():
    from gprMax.dgtd.yee_storage import Storage

    for values in json.loads(runtime.FITS.with_name("electric.json").read_text())["rows"].values():
        rows = np.asarray(values)
        np.testing.assert_array_equal(rows[:, 1:3], WHITNEY[:, 1:3])
        storage = Storage(np.full(3, 4), np.full(3, 6), (11, 11, 11), True, rows=rows)
        np.testing.assert_array_equal(storage.mass, storage.fraction)


def test_cache_signature_and_full_step_guard(tmp_path, monkeypatch):
    c = next(maps.plan())
    monkeypatch.setattr(modal.oblique, "admittance", lambda *a: (np.eye(2), np.eye(2)))
    monkeypatch.setattr(maps.transmission, "principal", lambda *a: (np.eye(2), np.eye(2), 1))
    path, _ = maps.generate(tmp_path, c)
    path2, _ = maps.generate(tmp_path, c, 62)
    assert path != path2
    with pytest.raises(ValueError):
        maps.generate(tmp_path, dict(c, theta_deg=30))
    with pytest.raises(ValueError):
        fit.Sample(tmp_path, dict(c, global_factor=0.99))
