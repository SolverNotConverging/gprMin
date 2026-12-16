"""Regression checks on frozen data, the independent strip and real host updates."""

import csv
import inspect
import io
import json
from importlib.util import find_spec
from zipfile import ZipFile

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.matching import REFERENCE, SPATIAL, WHITNEY, clock_rows, exchange_weight
from testing.dgtd.interface_matching import modal, strip
from testing.dgtd.interface_matching.sweep import cases
from testing.dgtd.subgrid_stability.run_dgtd import run


@pytest.mark.unit
@pytest.mark.parametrize("bad", [True, None, "", "whitney", "three_row", 1])
def test_interface_profile_is_keyword_only(bad):
    parameter = inspect.signature(g.SubGridDGTD).parameters["interface_matching"]
    assert parameter.kind == inspect.Parameter.KEYWORD_ONLY and parameter.default == "auto"
    with pytest.raises(ValueError, match="interface_matching"):
        g.SubGridDGTD(interface_matching=bad)
    with pytest.raises(TypeError):
        g.DGTDDomain(interface_matching="three-row")


@pytest.mark.unit
@pytest.mark.parametrize("matching", ["auto", "none", "three-row", "spatial-only"])
@pytest.mark.parametrize("aligned", [False, True])
def test_matching_and_triangulation_are_independent(matching, aligned):
    region = g.SubGridDGTD((0.01,) * 3, (0.02,) * 3, interface_matching=matching)
    region.add(g.DGTDMesh(max_frequency=3e9, match_yee=aligned))
    spec = region.make_spec()
    assert spec.interface_matching == matching and spec.match_yee is aligned


def _auto_scene(monkeypatch, factor, er, integrator, options, moving=False):
    from testing.dgtd.interface_matching.runtime_probe import DX, mesh

    scene = g.Scene()
    for obj in (
        g.Domain(p1=(14 * DX,) * 3),
        g.Discretisation(p1=(DX,) * 3),
        g.TimeStepStabilityFactor(f=factor),
        g.OMPThreads(n=1),
        g.PMLThickness(thickness=0),
        g.TimeWindow(iterations=64),
        g.Material(id="background", er=er, mr=1, se=0, sm=0),
        g.Box(p1=(0.0,) * 3, p2=(14 * DX,) * 3, material_id="background"),
        g.Waveform(id="wave", wave_type="ricker", amp=1, freq=8e9 / np.sqrt(er)),
        g.HertzianDipole(
            p1=(2 * DX, (4 if moving else 6) * DX, 5 * DX), polarisation="z", waveform_id="wave"
        ),
        g.Rx(id="probe", p1=(10 * DX, 7 * DX, 7 * DX), outputs=("Ez", "Hy")),
    ):
        scene.add(obj)
    region = g.SubGridDGTD((6 * DX,) * 3, (8 * DX,) * 3, **options)
    region.add(g.DGTDMesh("coarser", max_frequency=8e9))
    region.add(g.DGTDSolver(field_order=2, time_integrator=integrator))
    scene.add(region)
    data = mesh(2, 1)
    data["vertices"] *= 2
    data["tet_names"] = np.array(["background"])
    monkeypatch.setattr("gprMax.dgtd.runtime.read_mesh", lambda *args, **kwargs: data)
    if moving:
        scene.add(g.SrcSteps(p1=(5 * DX, 0, 0)))
    return scene


@pytest.mark.integration
def test_automatic_matching_rebinds_on_fixed_mesh(tmp_path, monkeypatch):
    # Only the middle source position intersects the optional exterior layers.
    scene = _auto_scene(monkeypatch, 1, 1, "verlet", {}, moving=True)
    g.run(
        scenes=[scene],
        outputfile=tmp_path / "shot",
        n=3,
        geometry_fixed=True,
        cpu_precision="double",
        hide_progress_bars=True,
    )
    profiles, hashes = [], set()
    for path in sorted(tmp_path.glob("shot*.h5")):
        with h5py.File(path) as h:
            dg = h["dgtd"]
            profiles.append(dg.attrs["interface_matching"])
            hashes.add(dg.attrs["mesh_sha256"])
            matched = profiles[-1] == "spatial-only"
            assert ("yee_storage" in dg) == matched
            assert ("interface_corrected_e" in dg.attrs) == matched
            assert np.isfinite(h["rxs/rx1/Ez"][:]).all()
    assert profiles == ["spatial-only", "none", "spatial-only"]
    assert len(hashes) == 1


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(
    "factor,er,integrator,expected",
    [
        (1, 1, "verlet", "spatial-only"),
        (0.9, 1, "verlet", "none"),
        (1, 4, "verlet", "none"),
        (1, 1, "lts-verlet", "none"),
    ],
)
def test_automatic_matching_matches_explicit_fields(
    tmp_path, monkeypatch, request, backend, factor, er, integrator, expected
):
    gpu = [request.getfixturevalue("gpu_device")] if backend == "cuda" else None
    records = []
    for label, options in (("default", {}), ("explicit", {"interface_matching": expected})):
        scene = _auto_scene(monkeypatch, factor, er, integrator, options)
        g.run(
            scenes=[scene],
            outputfile=tmp_path / label,
            cpu_precision="double",
            gpu_precision="double",
            gpu=gpu,
            hide_progress_bars=True,
        )
        with h5py.File(tmp_path / (label + ".h5")) as h:
            dg = h["dgtd"]
            a = dg.attrs
            assert a["interface_matching_requested"] == options.get("interface_matching", "auto")
            assert a["interface_matching"] == expected
            assert a["interface_matching_reason"]
            assert ("yee_storage" in dg) == (expected != "none")
            if expected != "none":
                np.testing.assert_array_equal(dg["yee_storage/rows"][:], SPATIAL)
            records.append(
                (
                    a["mesh_sha256"],
                    a["dt"],
                    a["exchange_filter_s2"],
                    np.stack([h["rxs/rx1/" + name][:] for name in ("Ez", "Hy")]),
                )
            )
    assert records[0][:3] == records[1][:3]
    assert np.all(np.linalg.norm(records[0][-1], axis=1) > 0)
    np.testing.assert_allclose(records[0][-1], records[1][-1], rtol=1e-12, atol=1e-15)


@pytest.mark.unit
@pytest.mark.parametrize("profile", ["three-row", "spatial-only"])
def test_three_row_rejects_local_clock(profile):
    region = g.SubGridDGTD((0.01,) * 3, (0.02,) * 3, interface_matching=profile)
    region.add(g.DGTDMesh(max_frequency=3e9))
    region.add(g.DGTDSolver(time_integrator="lts-verlet"))
    with pytest.raises(ValueError, match="uniform Verlet"):
        region.make_spec()


@pytest.mark.unit
def test_spatial_only_full_courant_fit():
    from testing.dgtd.interface_matching import spatial_fit as fit

    frozen = json.loads((modal.REPO / "runs/dgtd_spatial/fit.json").read_text())
    np.testing.assert_array_equal(SPATIAL, frozen["rows"])
    np.testing.assert_allclose(fit.unpack(fit.pack(SPATIAL)), SPATIAL, atol=1e-15)
    validation = fit.production_cases()
    assert len(validation) == 230
    assert all(float(row["host_courant_factor"]) == 1 for row in validation)
    train = [row for row in validation if fit.training(row)]
    assert len(train) == 28
    assert [row["case_id"] for row in train] == frozen["training"]
    assert SPATIAL.min() > 0 and fit.margins(SPATIAL).min() > 0
    np.testing.assert_allclose(SPATIAL.sum(axis=0)[1:], WHITNEY.sum(axis=0)[1:])


@pytest.mark.unit
def test_spatial_reflection_and_transmission_on_frozen_maps():
    from testing.dgtd.interface_matching import spatial_fit as fit

    with (
        np.load(fit.DATA / "planar_spectra.npz", allow_pickle=False) as maps,
        np.load(modal.REPO / "runs/dgtd_spatial/projections.npz", allow_pickle=False) as fields,
    ):
        for i in (5, 148):
            sample = fit.Sample(cases()[i - 1], maps, fields)
            result = sample.evaluate(SPATIAL, check=True)
            assert (result[0] < sample.ref[0]).all()
            assert (result[1] > sample.ref[1]).all()


@pytest.mark.unit
def test_frozen_coefficients_and_anchor_clock():
    choice = json.loads((modal.FROZEN / "joint.json").read_text())["smaller_diagonal"]
    np.testing.assert_array_equal(REFERENCE.ravel(), choice["coeff"])
    wave = modal.Wave(cases()[4])
    n, alpha, bound = modal.clock(wave, REFERENCE, choice["scale"])
    assert n == 120
    assert bound == pytest.approx(282.65056135557387, rel=1e-12)
    np.testing.assert_allclose(clock_rows(wave.t, n, alpha), REFERENCE, atol=2e-15, rtol=0)
    assert alpha == pytest.approx(0.00022112108923560609, rel=1e-12)


@pytest.mark.unit
def test_scaled_exchange_and_resolved_weights_match_all_archived_clocks():
    from gprMax.dgtd.matching import exchange_weight

    seen = set()
    with (modal.FROZEN / "clocks/clock_rule.csv").open() as source:
        for row in csv.DictReader(source):
            if row["model"] != "Clock rule":
                continue
            n, t = int(row["steps"]), float(row["courant"]) / np.sqrt(3)
            alpha = exchange_weight(float(row["bound"]), t) / 16
            assert alpha == pytest.approx(float(row["alpha"]), rel=1e-13)
            first = [float(row[name]) for name in ("C", "M_H", "r_H", "b_E")]
            original = first + json.loads(row["slow_rows"])
            np.testing.assert_allclose(
                clock_rows(t, n, alpha).ravel(), original, atol=2e-15, rtol=0
            )
            seen.add(n)
    assert seen == {60, 90, 108, 120}


@pytest.mark.unit
def test_frozen_y005_strip_matches_modal_solution():
    wave = modal.Wave(cases()[4])
    with ZipFile(modal.FROZEN / "planar_inputs.zip") as archive:
        raw = archive.read("runs/dgtd_filter_math/modes/P3_N6_45.npz")
    with np.load(io.BytesIO(raw)) as data:
        gload, gram = data["Y"][0, :120], data["L"][0]
    for model, rows, _, (_, alpha, _) in modal.variants(wave):
        r, s = modal.response(wave, rows, alpha, gload, gram)
        port, drive = strip.fine_period(wave, rows, alpha, gload, gram)
        actual, amps, checks, _ = strip.measure(wave, rows, port, drive)
        np.testing.assert_allclose(actual, r, atol=2e-12, rtol=0)
        np.testing.assert_allclose(amps, s, atol=2e-12, rtol=0)
        assert checks["fit_residual"] < 1e-12
        assert checks["moved_boundary"] < 1e-12
        if model in ("Whitney", "Combined"):
            expected = -28.110097 if model == "Whitney" else -46.532127
            assert 10 * np.log10(np.sum(abs(r[:, 1]) ** 2)) == pytest.approx(expected, abs=2e-6)
        balance = np.sum(abs(r) ** 2, axis=0) + modal.power(wave, gload, amps).sum(axis=0)
        np.testing.assert_allclose(balance, 1, atol=5e-8, rtol=0)


@pytest.mark.unit
@pytest.mark.parametrize("i", [0, 4, 7, 138, 205, 218, 241])
def test_strip_uniform_yee_floor(i):
    wave = modal.Wave(cases()[i])
    r, checks = strip.measure(wave, WHITNEY)
    assert np.max(abs(r)) < 2e-13
    assert checks["moved_probes"] < 2e-13
    assert checks["fit_condition"] < 100


@pytest.mark.unit
def test_spatial_courant_warning(monkeypatch):
    """Exercise the warning boundary without changing any simulation time step."""
    from unittest.mock import Mock

    from gprMax import model

    warning = Mock()
    monkeypatch.setattr(model.logger, "warning", warning)
    for profile, factor in (("none", 0.5), ("three-row", 0.5), ("spatial-only", 1.0)):
        model._warn_spatial_courant(profile, factor)
    warning.assert_not_called()
    model._warn_spatial_courant("spatial-only", 0.5)
    warning.assert_called_once()
    text = warning.call_args.args[0]
    assert "half Courant" in text and "full Courant" in text


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize(
    "profile,factor",
    # The legacy clock rule changes C0 and C1 with T and h. Check its
    # fixed point at the original clocks separately from the full-step fit.
    [("spatial-only", 1.0), *(("three-row", f) for f in (0.5, 0.75, 0.9, 1.0))],
)
def test_matched_random_cavity_clock_and_energy(tmp_path, profile, factor):
    meta = run(tmp_path, 2, 48, 4, host_courant=factor, interface_matching=profile, seed=2810)
    path = tmp_path / "dgtd_subgrid_p2.h5"
    with h5py.File(path) as h:
        dg = h["dgtd"]
        assert dg.attrs["interface_matching"] == profile
        assert dg.attrs["interface_assembly"] == "dual"
        n = 2 * dg.attrs["substeps_per_half_step"]
        t = dg.attrs["interface_host_step"]
        assert t == pytest.approx(factor / np.sqrt(3), rel=1e-11)
        assert dg.attrs["interface_fine_step"] == pytest.approx(t / n, rel=1e-14)
        full = exchange_weight(dg.attrs["interface_bound"], t)
        if profile == "spatial-only":
            assert dg.attrs["interface_clock_iterations"] == 0
            assert dg.attrs["exchange_alpha"] == pytest.approx(full, abs=1e-15, rel=1e-12)
            np.testing.assert_array_equal(dg["yee_storage/rows"][:], SPATIAL)
        else:
            assert dg.attrs["exchange_alpha"] == pytest.approx(full / 16, abs=1e-15, rel=1e-12)
            np.testing.assert_allclose(
                dg["yee_storage/rows"][:],
                clock_rows(t, n, dg.attrs["exchange_alpha"]),
                atol=6e-15,
                rtol=0,
            )
        for key, count in (("E", 354), ("H", 288)):
            data = dg["yee_storage"]
            assert np.min(data[key + "_mass"][:]) > 0
            assert len(np.unique(data[key + "_ids"][:])) == count
    assert meta["last_sample_step"] == 48
    energy = np.genfromtxt(path.with_suffix(".csv"), names=True, delimiter=",")["modified_energy_J"]
    np.testing.assert_allclose(energy / energy[0], 1, atol=5e-13, rtol=0)


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_three_row_cpu_cuda_same_mesh_and_fields(tmp_path, gpu_device):
    arrays = []
    for tag, dev in (("cpu", None), ("cuda", gpu_device)):
        run(
            tmp_path / tag,
            2,
            110,
            5,
            dev,
            host_courant=1.0,
            interface_matching="three-row",
            probes=True,
            seed=512,
        )
        path = tmp_path / tag / "dgtd_subgrid_p2.h5"
        with h5py.File(path) as h:
            fields = np.stack([r[k][:] for r in h["rxs"].values() for k in ("Ex", "Ey", "Ez")])
            arrays.append((h["dgtd"].attrs["mesh_sha256"], fields, h["dgtd/yee_storage/rows"][:]))
    assert arrays[0][0] == arrays[1][0]
    np.testing.assert_array_equal(arrays[0][2], arrays[1][2])
    assert np.linalg.norm(arrays[0][1]) > 0
    np.testing.assert_allclose(arrays[0][1], arrays[1][1], atol=1e-11, rtol=1e-11)


@pytest.mark.unit
def test_independent_bloch_pencil_and_two_periods():
    """A small nonzero-ky cell exercises all odd bins and both polarizations."""
    from testing.dgtd.interface_matching import bloch_check

    wave = modal.Wave(dict(cases()[4], dg_order=1, fine_cubes_per_host=1))
    n, alpha, _ = modal.clock(wave, REFERENCE, 1 / 16)
    mu = wave.poles(n)[0]
    radiation, gram = modal.oblique.admittance(1, 1, wave.ky, wave.kz, mu)
    phi = (wave.wc * wave.t + np.pi * np.arange(2 * n)) / n
    double = np.array(
        [bloch_check.sector(wave, 0, 0, 2 * n * np.sin(x / 2) / wave.t)[0] for x in phi]
    )
    np.testing.assert_allclose(double[::2], radiation, atol=5e-12, rtol=1e-10)
    _, roots = bloch_check.sector(wave, 0, 0, mu[0], modes=True)
    assert sorted(r["sign"] for r in roots if r["overlap"] > 0.95 and r["norm"] > 0) == [-1, 1]
    port, traces = bloch_check.two_periods(wave, REFERENCE, alpha, double, gram)
    first, drive = strip.fine_period(wave, REFERENCE, alpha, radiation, gram)
    np.testing.assert_allclose(port, first, atol=5e-12, rtol=1e-11)
    np.testing.assert_allclose(traces[:n], drive, atol=5e-12, rtol=1e-11)
    phase = np.exp(-1j * wave.wc * wave.t)
    np.testing.assert_allclose(traces[n:], phase * drive, atol=5e-12, rtol=1e-11)


@pytest.mark.unit
@pytest.mark.parametrize("direction", ["axial", "face", "body"])
def test_paired_scattering_polarizations_quadrature_and_clearance(direction):
    from testing.dgtd.interface_matching.scattering import ANGLE, Case, build, probe_indices

    axes = []
    for psi in (0, 90):
        case = Case(direction=direction, psi=psi)
        _, angles, weights, (k, e) = build(case, "none")
        np.testing.assert_allclose(np.linalg.norm(angles, axis=1), 1, atol=1e-14)
        np.testing.assert_allclose(angles[: len(ANGLE)] @ k, np.cos(np.deg2rad(ANGLE)), atol=2e-14)
        np.testing.assert_allclose(weights.sum(), 4 * np.pi, atol=1e-14)
        np.testing.assert_allclose(weights @ angles[2 * len(ANGLE) :], 0, atol=1e-14)
        np.testing.assert_allclose(k @ e, 0, atol=1e-14)
        assert len(np.unique(probe_indices(case), axis=0)) == 150
        axes.append(e)
    np.testing.assert_allclose(axes[0] @ axes[1], 0, atol=1e-14)
    with pytest.raises(ValueError, match="clearance"):
        Case(half=7, shift=1).validate()
    with pytest.raises(ValueError, match="enclosed"):
        Case(half=3, target="pec").validate()


@pytest.mark.unit
def test_finite_experiment_controls_restore_production():
    from gprMax.dgtd import coupling, yee_storage
    from testing.dgtd.interface_matching.factorial import control

    constructor = coupling.YeeStorage
    with control("temporal"):
        assert yee_storage.REFERENCE is WHITNEY
        assert yee_storage.clock_rows(0.4, 22, 0) is WHITNEY
        assert yee_storage.EXCHANGE_SCALE == 1 / 16
    with control("spatial"):
        assert yee_storage.REFERENCE is REFERENCE
        assert yee_storage.EXCHANGE_SCALE == 1
    with control("tensor"):
        assert coupling.YeeStorage.keywords == {"assembly": "tensor"}
    assert coupling.YeeStorage is constructor
    assert yee_storage.clock_rows is clock_rows
    assert yee_storage.REFERENCE is REFERENCE
    assert yee_storage.EXCHANGE_SCALE == 1 / 16


@pytest.mark.unit
def test_finite_transient_chain_and_both_exchange_maps():
    """Damp the test signal enough that the distant back wall cannot affect the comparison."""
    from testing.dgtd.interface_matching import transient
    from testing.dgtd.interface_matching.transient_report import impulse_poles

    case = dict(cases()[4], dg_order=1, fine_cubes_per_host=1)
    wave = modal.Wave(case, eta=0.9)
    n, steps, alpha = 8, 96, 0.001
    h = wave.t / n
    blocks = transient.stack(wave, *transient.projection(wave, 0, 0))
    kernel = transient.impulse(blocks, h, 38, n * steps)
    mu, _, phi = wave.poles(n)
    radiation, gram = modal.oblique.admittance(1, 1, wave.ky, wave.kz, mu)
    dft = np.exp(1j * np.outer(phi, np.arange(steps * n) + 0.5))
    measured = np.einsum("ik,kab->iab", dft, kernel)
    np.testing.assert_allclose(measured, radiation, atol=5e-13, rtol=0)
    probes = impulse_poles(case, 38, n, (0, 0), kernel, eta=0.9)
    assert max(probe["max_error"] for probe in probes) < 5e-13
    port, fields = strip.fine_period(wave, REFERENCE, alpha, radiation, gram)
    readout, drive = transient.advance_port(kernel, REFERENCE, n, h, alpha, wave.q)
    phase = wave.wc * wave.t
    weights = np.exp(1j * phase * np.arange(steps))
    read = wave.t * (
        0.5 * np.exp(0.5j * phase) * readout[0]
        + np.cos(phase / 2) * np.einsum("i,iab->ab", weights[1:], readout[1:])
    )
    read *= (2 * np.sin(phase / 2) / wave.t) / wave.omega
    sample = np.einsum("i,ikab->kab", weights, drive.reshape(steps, n, 2, 2))
    sample *= wave.t * np.cos(wave.w * wave.t / 2)
    np.testing.assert_allclose(port, read, atol=5e-13, rtol=0)
    np.testing.assert_allclose(fields, sample, atol=5e-13, rtol=0)


@pytest.mark.unit
def test_transmitted_phase_independent_of_eigenvector_phase(monkeypatch):
    from testing.dgtd.interface_matching import bloch_check, transmission

    wave = modal.Wave(cases()[4])
    electric, flux, kx = transmission.principal(wave, 120)
    assert kx > 0 and np.linalg.eigvalsh(flux).min() > 0
    # In vacuum the projected transverse field and the longitudinal
    # energy flux agree up to discretization of the physical branch.
    normal = kx / np.linalg.norm([kx, wave.ky, wave.kz])
    np.testing.assert_allclose(normal * electric.conj().T @ electric, flux, rtol=2e-5, atol=2e-5)
    pencil = bloch_check.pencil

    def rephase(*args, **kwargs):
        load, branches = pencil(*args, **kwargs)
        return load, [(k, 1j * psi, -1j * dual, p) for k, psi, dual, p in branches]

    monkeypatch.setattr(bloch_check, "pencil", rephase)
    rotated, second, _ = transmission.principal(wave, 120)
    np.testing.assert_allclose(rotated, electric, atol=1e-13)
    np.testing.assert_allclose(second, flux, atol=1e-13)


@pytest.mark.unit
def test_diagonal_transient_symmetry_requires_a_measured_mirror():
    from testing.dgtd.interface_matching import transient
    from testing.dgtd.interface_matching.transient_report import complete_diagonal

    case = dict(cases()[218], dg_order=1, fine_cubes_per_host=2)
    wave = modal.Wave(case)
    inputs = {5: (case, 8, 2), 11: (case, 8, 2)}

    def sector(d, i, j):
        blocks = transient.stack(wave, *transient.projection(wave, i, j))
        return transient.impulse(blocks, wave.t / 8, d, 16)

    short = {(i, j): sector(5, i, j) for i in range(2) for j in range(2)}
    long = {(i, j): sector(11, i, j) for i, j in short if i <= j}
    with pytest.raises(ValueError, match="Missing transverse"):
        complete_diagonal(inputs, {11: long}, 11)
    wrong = {**short, (1, 0): short[1, 0] * 1.01}
    with pytest.raises(ArithmeticError, match="Mirror symmetry"):
        complete_diagonal(inputs, {5: wrong, 11: long}, 11)
    checks = complete_diagonal(inputs, {5: short, 11: long}, 11)
    assert len(checks) == 3 and max(item["relative_L2"] for item in checks) < 1e-12
    np.testing.assert_allclose(long[1, 0], sector(11, 1, 0), atol=1e-15, rtol=1e-12)


@pytest.mark.unit
def test_transient_uniform_yee_probes_and_time_offsets():
    from testing.dgtd.interface_matching import transient

    wave = modal.Wave(cases()[4])
    fields, _ = transient.march(wave, 384, 18)
    for probes in (range(4, 9), range(10, 15)):
        reflected, incident, residual, condition = transient.extract(wave, fields, probes)
        assert abs(reflected).max() < 1e-6
        assert abs(incident).max() > 1
        assert residual < 2e-6 and condition < 10


@pytest.mark.unit
@pytest.mark.parametrize("assembly", ["dual", "tensor", "interior"])
@pytest.mark.parametrize("magnetic", [True, False])
def test_six_face_mass_is_mirror_symmetric(assembly, magnetic):
    from gprMax.dgtd.yee_storage import Storage

    for cells in [2, 4, 5]:
        lo, hi = np.full(3, 4), np.full(3, 4 + cells)
        shape = (3,) + (9 + cells,) * 3
        storage = Storage(lo, hi, shape[1:], magnetic, assembly=assembly)
        if cells == 2 and assembly == "interior":
            np.testing.assert_array_equal(storage.mass, storage.fraction)
        else:
            assert np.any(storage.mass != storage.fraction)
        component, *coord = np.unravel_index(storage.ids, shape)
        for axis in range(3):
            reflected = coord.copy()
            half = (component == axis) != magnetic
            reflected[axis] = lo[axis] + hi[axis] - coord[axis] - half
            ids = np.ravel_multi_index((component, *reflected), shape)
            pairs = storage.indices(ids)
            np.testing.assert_allclose(storage.mass, storage.mass[pairs], rtol=1e-15, atol=1e-15)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_driven_nonvacuum_yee_host_uses_background_speed(tmp_path):
    """Exercise physical host material IDs, the cached curl tables and the resolved HDF5 clock."""
    dx = 0.003
    scene = g.Scene()
    for item in (
        g.Domain(p1=(14 * dx,) * 3),
        g.Discretisation(p1=(dx,) * 3),
        g.TimeStepStabilityFactor(f=1),
        g.OMPThreads(n=1),
        g.PMLThickness(thickness=0),
        g.TimeWindow(iterations=16),
        g.Material(id="glass", er=2.5, mr=1.6, se=0, sm=0),
        g.Box(p1=(0.0,) * 3, p2=(14 * dx,) * 3, material_id="glass"),
        g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=3e9),
        g.HertzianDipole(p1=(dx, 3 * dx, 4 * dx), polarisation="z", waveform_id="pulse"),
        g.Rx(id="probe", p1=(dx,) * 3, outputs=("Ez",)),
    ):
        scene.add(item)
    box = g.SubGridDGTD((6 * dx,) * 3, (8 * dx,) * 3, interface_matching="three-row")
    box.add(g.DGTDMesh("coarser", max_frequency=3e9, min_size=dx, max_size=2 * dx))
    box.add(g.DGTDSolver(field_order=2, time_integrator="verlet"))
    scene.add(box)
    g.run(
        scenes=[scene],
        outputfile=tmp_path / "host",
        cpu_precision="double",
        hide_progress_bars=True,
    )
    with h5py.File(tmp_path / "host.h5") as h:
        a = h["dgtd"].attrs
        t = a["host_dt"] * (299792458 / 2) / dx
        n = 2 * a["substeps_per_half_step"]
        assert a["interface_host_step"] == pytest.approx(t, rel=1e-11)
        np.testing.assert_allclose(
            h["dgtd/yee_storage/rows"][:], clock_rows(t, n, a["exchange_alpha"]), atol=1e-13, rtol=0
        )
        assert 0 < np.linalg.norm(h["rxs/rx1/Ez"][:]) < np.inf


@pytest.mark.integration
@pytest.mark.parametrize("profile", ["none", "three-row", "spatial-only"])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_homogeneous_host_and_subgrid_field_scaling(
    tmp_path, monkeypatch, request, profile, backend
):
    """Check similarity for general profiles and the vacuum limit of the spatial fit.

    Its full step corresponds to 8/9 in vacuum. Only this rescaling keeps
    c*dt/dx identical for the dimensionless field comparison.
    """
    from testing.dgtd.interface_matching.runtime_probe import DX, mesh

    gpu = [request.getfixturevalue("gpu_device")] if backend == "cuda" else None
    outputs = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    points = ((3, 6, 5), (5, 7, 6), (6, 7, 7), (7, 7, 7), (10, 8, 9))

    def simulate(name, er, mr):
        delay = np.sqrt(er * mr)
        scene = g.Scene()
        for item in (
            g.Domain(p1=(14 * DX,) * 3),
            g.Discretisation(p1=(DX,) * 3),
            g.TimeStepStabilityFactor(f=1 if profile == "spatial-only" else 8 * delay / 9),
            g.OMPThreads(n=1),
            g.PMLThickness(thickness=0),
            g.TimeWindow(iterations=128),
            g.Material(id=name, er=er, mr=mr, se=0, sm=0),
            g.Box(p1=(0.0,) * 3, p2=(14 * DX,) * 3, material_id=name),
            # The electric source term is proportional to dt J / epsilon.
            g.Waveform(id="wave", wave_type="ricker", amp=er / delay, freq=8e9 / delay),
            g.HertzianDipole(p1=(2 * DX, 6 * DX, 5 * DX), polarisation="z", waveform_id="wave"),
        ):
            scene.add(item)
        for i, point in enumerate(points):
            scene.add(g.Rx(id=f"p{i}", p1=tuple(DX * np.array(point)), outputs=outputs))
        region = g.SubGridDGTD((6 * DX,) * 3, (8 * DX,) * 3, interface_matching=profile)
        region.add(g.DGTDMesh("coarser", max_frequency=8e9 / delay))
        region.add(g.DGTDSolver(field_order=2, time_integrator="verlet"))
        scene.add(region)
        data = mesh(2, 1)
        data["vertices"] *= 2
        data["tet_names"] = np.array([name])
        monkeypatch.setattr("gprMax.dgtd.runtime.read_mesh", lambda *args, **kwargs: data)
        g.run(
            scenes=[scene],
            outputfile=tmp_path / name,
            cpu_precision="double",
            gpu_precision="double",
            gpu=gpu,
            hide_progress_bars=True,
        )
        with h5py.File(tmp_path / (name + ".h5")) as h:
            attrs = h["dgtd"].attrs
            clock = [
                attrs["substeps_per_half_step"],
                attrs["interface_bound_s2_inv"] * delay**2,
                attrs["exchange_filter_s2"] / delay**2,
                attrs["dt"] / delay,
            ]
            if profile != "none":
                clock.extend(h["dgtd/yee_storage/rows"][:].ravel())
                clock.append(attrs["exchange_alpha"])
            fields = np.array([[rx[k][:] for k in outputs] for rx in h["rxs"].values()])
            fields[:, 3:] *= np.sqrt(mr / er)
            return clock, fields

    reference, fields = simulate("uniform", 1, 1)
    assert reference[2] > 0
    assert np.isfinite(fields).all() and np.linalg.norm(fields) > 0
    if profile == "spatial-only":
        # A custom material with vacuum properties is valid. Resolve the
        # material before deciding whether to accept the requested profile.
        for name, er, mr in (("dielectric", 4, 1), ("magnetic", 1, 4)):
            with pytest.raises(ValueError, match="spatial-only matching requires vacuum"):
                simulate(name, er, mr)
        return
    for name, er, mr in (("dielectric", 81 / 64, 1), ("magnetic", 9 / 8, 9 / 8)):
        clock, scaled = simulate(name, er, mr)
        np.testing.assert_allclose(clock, reference, rtol=5e-12, atol=0)
        # Normalize separately for each E and H component at every location.
        norm = np.linalg.norm(fields, axis=-1)
        assert np.all(norm > 0)
        relative = np.linalg.norm(scaled - fields, axis=-1) / norm
        assert relative.max() < 1e-10


@pytest.mark.unit
@pytest.mark.parametrize("width", [2, 4])
def test_mixed_clock_divergence_uses_face_area_and_fast_state(width):
    from types import SimpleNamespace

    from gprMax.dgtd.yee_storage import Storage
    from testing.dgtd.interface_matching.flux_closure import center, geometry
    from testing.dgtd.interface_matching.yee_flux import difference
    from testing.dgtd.subgrid_stability.run_dgtd import _exterior_fractions

    def curl(e):
        dx = np.roll(e, -1, axis=1) - e
        dy = np.roll(e, -1, axis=2) - e
        dz = np.roll(e, -1, axis=3) - e
        return np.array([dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]])

    rng = np.random.default_rng(11444)
    link = SimpleNamespace(lo=np.full(3, 4), hi=np.full(3, 4 + width))
    shape = (width + 9,) * 3
    storage = Storage(link.lo, link.hi, shape, True)
    link.storage = SimpleNamespace(h=storage)
    e, h = map(np.array, _exterior_fractions(shape, link))
    # A shared-edge electric field drives exactly the exterior fast magnetic faces.
    kick = curl(rng.standard_normal(e.shape) * ((e > 0) & (e < 1)))
    link.h_ids = np.flatnonzero((kick != 0) & (h > 0))
    mass = h.copy()
    mass.ravel()[storage.ids] = storage.mass
    mass.ravel()[link.h_ids] = 0
    factor, groups = geometry(link, mass)
    assert groups["face"].sum() == 6 * width**2
    assert groups["edge"].sum() == 12 * width

    electric = rng.standard_normal(e.shape)
    published = rng.standard_normal(h.shape)
    # Add an independent fast update. Its discrete divergence is zero.
    exact = published + (kick - 0.3 * curl(electric)) / factor
    state = exact.ravel()[link.h_ids]
    final = center([*electric, *published], factor, 0.3, link.h_ids, state)
    exterior = np.logical_or.reduce(list(groups.values()))
    np.testing.assert_allclose(difference(factor * (final - published))[exterior], 0, atol=5e-15)
    for k in ["face", "edge"]:
        assert np.max(abs(difference(final - published)[groups[k]])) > 0.01
    # Using the clipped energy mass directly halves the crossing flux.
    assert np.max(abs(difference(factor * h * (final - published))[groups["face"]])) > 0.1


@pytest.mark.unit
def test_exterior_flux_distinguishes_physical_and_weighted_field():
    from testing.dgtd.interface_matching.yee_flux import difference, sample

    # The forward Yee differences commute. A curl divided by directional
    # magnetic masses is solenoidal only when the masses are applied again.
    rng = np.random.default_rng(182)
    e = rng.normal(size=(3, 9, 9, 9))
    curl = np.empty_like(e)
    for c in range(3):
        i, j = (c + 1) % 3, (c + 2) % 3
        curl[c] = np.roll(e[j], -1, axis=i) - e[j] - np.roll(e[i], -1, axis=j) + e[i]
    mass = rng.uniform(0.7, 1.4, size=e.shape)
    masks = {"all": np.ones((8,) * 3, bool)}
    np.testing.assert_allclose(difference(curl), 0, atol=5e-15)
    physical, weighted = sample(curl / mass, mass, masks, None)
    assert physical["relative_divergence"] > 0.01
    assert weighted["relative_divergence"] < 1e-14
    first = {}
    initial = rng.normal(size=e.shape)
    list(sample(initial, mass, masks, first))
    physical, weighted = sample(initial + curl / mass, mass, masks, first)
    assert weighted["relative_divergence"] > 0.01
    assert weighted["relative_change"] < 1e-14
    assert physical["relative_change"] > 0.01


@pytest.mark.unit
@pytest.mark.parametrize("widths", [(1, 1, 1), (2, 3, 5), (6, 4, 3)])
@pytest.mark.parametrize("magnetic", [False, True])
def test_exterior_storage_by_incident_cell_quadrature(widths, magnetic):
    """Enumerate every edge and face of exterior cells, including concave dual volumes."""
    from itertools import product

    from gprMax.dgtd.yee_storage import Storage

    lo = (3, 4, 3)
    hi = tuple(x + w for x, w in zip(lo, widths))
    shape = tuple(x + 4 for x in hi)
    storage = Storage(lo, hi, shape, magnetic)
    fraction = np.zeros((3, *shape))
    mass = np.zeros_like(fraction)
    part = 0.5 if magnetic else 0.25
    # An E edge may be reached by four voxels. A magnetic face may be
    # reached by two. Build the weights with no face-prism clipping logic.
    offsets = [
        list(product(*(range(2) if (c == d) == magnetic else range(1) for d in range(3))))
        for c in range(3)
    ]
    for cell in np.ndindex(*(n - 1 for n in shape)):
        outside = [d for d, x in enumerate(cell) if x < lo[d] or x >= hi[d]]
        if not outside:
            continue
        d = outside[0]
        for c in range(3):
            for offset in offsets[c]:
                point = tuple(x + dx for x, dx in zip(cell, offset))
                rate = 1.0
                if len(outside) == 1:
                    # Use half-cell coordinates so that j handles both staggerings.
                    x2 = 2 * point[d] + int((c == d) != magnetic)
                    j = min(abs(x2 - 2 * lo[d]), abs(x2 - 2 * hi[d])) // 2
                    if j < 3:
                        ce, mh, rh, be = REFERENCE[j]
                        f = 0.5 if j == 0 else 1.0
                        if magnetic:
                            rate = f / rh if c == d else mh
                        else:
                            rate = 1 / be if c == d else ce / f
                fraction[(c, *point)] += part
                mass[(c, *point)] += part * rate
    np.testing.assert_array_equal(storage.ids, np.flatnonzero(mass != fraction))
    np.testing.assert_array_equal(storage.fraction, fraction.ravel()[storage.ids])
    np.testing.assert_allclose(storage.mass, mass.ravel()[storage.ids], rtol=2e-15, atol=0)


@pytest.mark.unit
def test_transient_fine_return_and_power_include_the_magnetic_half_step():
    from testing.dgtd.interface_matching.transient_report import transmitted

    wave = modal.Wave(cases()[4])
    n = 8
    trace = np.zeros((4, n, 2, 2), complex)
    trace[0, 0] = np.eye(2)
    kernel = np.zeros((4 * n, 2, 2), complex)
    kernel[0] = np.diag([1.0, 0.5])
    kernel[3] = [[0.2, 0.1j], [-0.1j, 0.2]]
    phase = wave.w * wave.t
    phi = (phase + 2 * np.pi * np.arange(n)) / n
    drive = np.broadcast_to(np.eye(2) * np.exp(0.5j * phase) / n, (n, 2, 2))
    measured, load, power = transmitted(wave, kernel, trace, np.eye(2), drive)
    exact = sum(np.exp(1j * phi[:, None, None] * (i + 0.5)) * kernel[i] for i in (0, 3))
    np.testing.assert_allclose(measured.reshape(kernel.shape), kernel, atol=1e-14)
    np.testing.assert_allclose(load, exact @ drive, atol=1e-14)
    np.testing.assert_allclose(power, modal.power(wave, exact, drive), atol=1e-14)


@pytest.mark.unit
def test_polarization_bound_uses_one_common_incident_field():
    """Two improved columns can conceal a regression for a coherent excitation."""
    from testing.dgtd.interface_matching.polarization import extreme

    x = np.eye(2) / 2
    y = np.array([[0.4, 0.2j], [-0.2j, 0.4]])
    v, first, second = extreme(x, y)
    np.testing.assert_allclose(abs(v), 1 / np.sqrt(2), atol=1e-14)
    np.testing.assert_allclose(v[1] / v[0], -1j, atol=1e-14)
    np.testing.assert_allclose([first, second], 20 * np.log10([0.5, 0.6]), atol=1e-14)
    _, before, after = extreme(x, y, linear=True)
    assert before > after
    np.testing.assert_allclose(after, 10 * np.log10(0.2), atol=1e-14)


@pytest.mark.unit
def test_mixed_mode_power_requires_off_diagonal_closure():
    from testing.dgtd.interface_matching.polarization import operators

    wave = modal.Wave(cases()[4])
    target = np.diag(wave.target)
    drive = np.eye(2)[None, :, :]
    load = target[None, :, :].astype(complex)
    y, _, error, _ = operators(wave, np.zeros((2, 2)), drive, load)
    np.testing.assert_allclose(y, target)
    assert error < 1e-14
    # Both columns separately conserve power despite this imaginary cross term.
    load[0, 0, 1] = 0.01j
    load[0, 1, 0] = -0.01j
    with pytest.raises(ArithmeticError, match="mixed input"):
        operators(wave, np.zeros((2, 2)), drive, load)


@pytest.mark.unit
def test_causal_port_matches_finite_matrix_update():
    from testing.dgtd.interface_matching.direct_check import check
    from testing.dgtd.interface_matching.planar_report import table

    data = table(modal.FROZEN / "direct.csv")
    row = next(data[(data.method == "revised") & (data.substeps == 26)].itertuples())
    result = check(row, periods=3)
    for name in ("max_readout_error", "max_trace_error", "max_R_error", "max_spectrum_error"):
        assert result[name] < 1e-10


@pytest.mark.unit
def test_stock_extension_uses_identical_controls(tmp_path):
    from testing.dgtd.interface_matching.factorial import jobs_for
    from testing.dgtd.interface_matching.scatter_batch import plan
    from testing.dgtd.interface_matching.scattering import Case

    for name in ("pec", "ghost"):
        (tmp_path / f"stock-{name}-standard-h8.npz").touch()
    jobs = jobs_for(tmp_path, tmp_path, None, 2, ["axial"], ["temporal", "spatial"], 8)
    assert len(jobs) == 8
    reference = {case for case in plan("stock-tail") if case.record == 8}
    assert len(reference) == 2
    for job in jobs.values():
        assert Case(**job["case"]) in reference
        assert job["command"][-2:] == ["--stock-record", "8"]
        assert job["case"]["pml"] == 6
    with pytest.raises(ValueError, match="axial"):
        jobs_for(tmp_path, tmp_path, None, 2, ["face"], [], 8)


@pytest.mark.unit
def test_probe_tail_uses_squared_fields_and_physical_time():
    from testing.dgtd.interface_matching.duration_report import late_peak, late_trace

    dt = 1e-11
    n = np.arange(2000)
    field = np.stack([np.sin(n * 2 * np.pi / 25), np.cos(n * 2 * np.pi / 25)])
    field[:, 1000:] *= 0.01
    trace = late_trace(field, dt, 1000)
    np.testing.assert_allclose(trace[trace.start_s >= 1e-8].relative_power, 1e-4)
    peak, spacing, ratio = late_peak(field, dt)
    assert peak == pytest.approx(4e9)
    assert spacing == pytest.approx(1e8)
    assert ratio == pytest.approx(0.01 / np.hypot(1, 0.01))
    with pytest.raises(ArithmeticError, match="normalize"):
        late_trace(0 * field, dt, 1000)


@pytest.mark.unit
def test_archive_rechecks_original_measurements(tmp_path):
    import gzip

    from testing.dgtd.interface_matching.archive import raw_index
    from testing.dgtd.interface_matching.sweep import digest

    batch = tmp_path / "pulse"
    batch.mkdir()
    key = "d1024-m0-l1"
    path = batch / (key + ".npy")
    np.save(path, np.eye(2))
    measurement = {"shape": [2, 2], "sha256": digest(path)}
    manifest = {"completed": {key: measurement}}
    (batch / "manifest.json").write_text(json.dumps(manifest))
    patch = tmp_path / "solver-only.patch"
    patch.write_text("patch")
    wheel = tmp_path / "wheel" / "package.whl"
    wheel.parent.mkdir()
    wheel.write_bytes(b"wheel")
    dest = tmp_path / "summary"
    dest.mkdir()
    raw_index(tmp_path, dest)
    verified = (dest / "raw_checksums.json.gz").read_bytes()
    index = json.loads(gzip.decompress(verified))
    assert index["solver-only.patch"] == digest(patch)
    assert index["wheel/package.whl"] == digest(wheel)
    np.save(path, 2 * np.eye(2))
    with pytest.raises(ValueError, match="differs from batch manifest"):
        raw_index(tmp_path, dest)
    assert (dest / "raw_checksums.json.gz").read_bytes() == verified


@pytest.mark.unit
def test_archive_requires_explicit_stops_and_preserves_failed_jobs(tmp_path):
    from testing.dgtd.interface_matching.archive import index

    batch = tmp_path / "coarse"
    batch.mkdir()
    manifest = dict(
        argv=["window_sweep.py"],
        jobs={"sphere": {}, "control": {}},
        completed={"sphere": {}},
        failed={"control": "interrupted"},
        status="failed",
    )
    path = batch / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="failed jobs"):
        index(tmp_path, tmp_path, set())
    index(tmp_path, tmp_path, set(), {"coarse"})
    with (tmp_path / "batches.csv").open() as stream:
        (row,) = csv.DictReader(stream)
    assert (row["status"], row["complete"], row["failed"]) == ("stopped", "1", "1")
    assert "control" in row["note"]
    manifest["jobs"]["missing"] = {}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Inconsistent"):
        index(tmp_path, tmp_path, set(), {"coarse"})


@pytest.mark.unit
def test_split_impulse_restarts_check_norms_and_reject_gaps(tmp_path):
    from testing.dgtd.interface_matching.archive import pulse_retry
    from testing.dgtd.interface_matching.sweep import digest

    shared = dict(case="Y219", depth=10, h=0.01, n=2, steps=1, source="abc", failed={})
    a = dict(m=0, l=0, phase=[1, 2], projection_norm=1, fine_step=2, norm=5)
    b = dict(m=0, l=1, phase=[2, 1], projection_norm=0.5)
    old = dict(shared, jobs={"a": a, "b": b}, completed={}, status="running")

    for name, jobs, key in (("part", old["jobs"], "a"), ("rest", {"b": b}, "b")):
        folder = tmp_path / name
        folder.mkdir()
        path = folder / (key + ".npy")
        np.save(path, np.array([np.eye(2), np.diag([3, 4])]))
        current = dict(
            shared,
            jobs=jobs,
            completed={key: {"sha256": digest(path)}},
            status="complete" if key == "b" else "running",
        )
        (folder / "manifest.json").write_text(json.dumps(current))
    assert "reproduced 1" in pulse_retry(tmp_path, old, ("part", "rest"))
    with pytest.raises(ValueError, match="Unfinished"):
        pulse_retry(tmp_path, old, ("part",))
    with pytest.raises(ValueError, match="Incompatible"):
        pulse_retry(tmp_path, old, ("rest",))
    a["norm"] = 6
    with pytest.raises(AssertionError):
        pulse_retry(tmp_path, old, ("part", "rest"))


@pytest.mark.integration
def test_sparse_pulse_curl_open_ends_and_both_signs(tmp_path_factory, monkeypatch):
    import sys

    pytest.importorskip("Cython", minversion="3")
    from testing.dgtd.interface_matching.sparse_pulse import load_operator

    # Limit the Cython import hook and build directory to this check.
    monkeypatch.setattr(sys, "meta_path", sys.meta_path.copy())
    # MSVC repeats the cache directory in its generated C and object paths.
    monkeypatch.setenv("DGTD_CYTHON_CACHE", str(tmp_path_factory.mktemp("dg")))
    curl = load_operator()
    rng = np.random.default_rng(1871)

    def matrix(rows, columns):
        z = rng.normal(size=(rows, columns)) + 1j * rng.normal(size=(rows, columns))
        z[rng.random(z.shape) < 0.5] = 0
        return z

    n, depth = 9, 48
    base, forward = matrix(n, n), matrix(3, 5)
    op = curl(base, forward, depth)
    field = np.zeros((n, depth + 2, 2), complex)
    field[:, 1:-1] = matrix(n, 2 * depth).reshape(n, depth, 2)
    rhs = np.einsum("ij,jkl->ikl", base, field[:, 1:-1])
    rhs[-3:] += np.einsum("ij,jkl->ikl", forward, field[:5, 2:])
    rhs[:5] += np.einsum("ij,jkl->ikl", forward.conj().T, field[-3:, :-2])
    x = field.view(float).ravel()
    for sign in (-1.0, 1.0):
        output = field.copy()
        op.apply(output.view(float).ravel(), x, sign)
        np.testing.assert_allclose(output[:, 1:-1], field[:, 1:-1] + sign * rhs, atol=1e-13)
        np.testing.assert_array_equal(output[:, [0, -1]], 0)
    with pytest.raises(ValueError, match="distinct"):
        op.apply(x, x, 1.0)
    with pytest.raises(ValueError, match="distinct"):
        op.apply(x.copy()[:-1], x, 1.0)
    with pytest.raises(ValueError, match="multiple"):
        curl(base, forward, depth - 1)
    load_operator.cache_clear()


@pytest.mark.unit
def test_stock_fine_phase_sum_and_signed_aliases():
    from testing.dgtd.interface_matching.stock_fine import TONE, phases, unfold
    from testing.dgtd.interface_matching.stock_fine_report import direct, rms

    n, steps, dt = 18, 1200, 5.0e-12
    t = (np.arange(steps * n) + 1) * (dt / n)
    weight = phases(steps, dt, n)
    for harmonic in (-1, 0, 2):
        # All three signals are indistinguishable at integer host ticks.
        samples = np.exp(2j * np.pi * (TONE + harmonic / dt) * t).reshape(steps, n)
        q, amplitude = unfold(np.sum(weight * samples, axis=0))
        expected = (q == harmonic).astype(float)
        np.testing.assert_allclose(amplitude, expected, atol=5e-12)
    rng = np.random.default_rng(181)
    history = rng.normal(size=(steps * n, 96))
    q, folded = unfold(np.einsum("kj,kjl->jl", weight, history.reshape(steps, n, 96)))
    measured = direct(history, dt, n, TONE + q / dt)
    np.testing.assert_allclose(folded, measured, atol=1e-12)
    uniform = np.ones((n, 4, 5, 3), complex) * (1 + 1j)
    np.testing.assert_allclose(rms(uniform, np.eye(5), np.arange(1, 5)), np.sqrt(6))
    with pytest.raises(ValueError, match="late-time"):
        phases(3, dt, n)


@pytest.mark.unit
def test_stock_clock_prediction_and_fine_frequency_mapping():
    from testing.dgtd.interface_matching.stock_clock import observed, prediction, spectrum
    from testing.dgtd.interface_matching.stock_fine import START

    dt, n = 5e-12, 18
    steps = int(np.ceil(START / dt)) + 2000  # Exactly 40 carrier cycles in the late window.
    host = 4e9
    shifted = prediction(dt, 36, n, host)
    assert prediction(dt, n, n, host) == pytest.approx(host)
    assert shifted > host
    expected = n * np.sin(np.pi * (1 - host * dt) / n)
    assert 36 * np.sin(np.pi * (1 - shifted * dt) / 36) == pytest.approx(expected)
    with pytest.raises(ValueError, match="host frequency"):
        prediction(dt, n, frequency=0.6 / dt)
    # The host cannot separate these tones, the finer sampling can.
    t = (np.arange(steps * n) + 1) * dt / n
    fast = np.cos(2 * np.pi * (1 / dt - host) * t)
    slow = np.cos(2 * np.pi * host * t)
    np.testing.assert_allclose(fast[n - 1 :: n], slow[n - 1 :: n], atol=2e-11)
    for signal, fold in ((fast, True), (slow, False)):
        f, amplitude = spectrum(signal[None], dt, n, fold=fold)
        peak, height = observed(f, amplitude)
        assert peak == pytest.approx(host)
        assert height == pytest.approx(0.5, abs=1e-6)
        zero, other = spectrum(signal[None], dt, n, fold=not fold)
        np.testing.assert_array_equal(zero, f)
        assert other[f == peak].item() < 1e-7
    with pytest.raises(ValueError, match="Incomplete"):
        spectrum(fast[None, :-1], dt, n, fold=True)


@pytest.mark.unit
def test_stock_focus_preserves_local_mass_and_signed_frequency(monkeypatch):
    from testing.dgtd.interface_matching import stock_clock, stock_fine

    n, steps, dt = 6, 1000, 5e-12
    rng = np.random.default_rng(832)
    ids = [2, 1]
    monkeypatch.setattr(stock_clock, "PROBES", ids)
    mass = np.array([[3.0, 1.25], [1.25, 1.0]])
    det = np.array([0.4, 0.7, 1.2])
    x = rng.normal(size=(n * steps, len(det), len(mass), 3))
    phases = stock_fine.phases(steps, dt, n)
    response = np.einsum("ab,abijk->bijk", phases, x.reshape(steps, n, *x.shape[1:]))
    _, electric = stock_fine.unfold(response)
    data = dict(
        probe_elements=ids,
        probe_fields=x[:, ids],
        steps=steps,
        mass=mass,
        determinant=det,
        electric=electric,
    )
    values = stock_clock.focus(data, dt, n)
    expected = np.einsum("teij,ik,tekj,e->t", x[:, ids], mass, x[:, ids], det[ids])
    np.testing.assert_allclose((values**2).sum(axis=0), expected, rtol=1e-13)
    data["electric"][-1, 2, 0, 1] += 1
    with pytest.raises(AssertionError):
        stock_clock.focus(data, dt, n)


@pytest.mark.unit
def test_late_stock_spectrum_resolves_a_detuned_line():
    from testing.dgtd.interface_matching.window_report import late_spectrum

    dt, f0 = 1e-11, 3.992e9
    steps = int(np.ceil(3.2e-9 / dt)) + 25000
    t = dt * np.arange(steps)
    x = np.cos(2 * np.pi * f0 * t)
    freq, amp, spacing = late_spectrum(np.stack([x, 2 * x]), dt)
    assert spacing == pytest.approx(4e6)
    assert np.diff(freq) == pytest.approx(1e6)
    assert freq[amp.argmax()] == pytest.approx(f0)
    assert amp.max() == pytest.approx(0.5)
    with pytest.raises(ValueError, match="Zero reference"):
        late_spectrum(x[None] * 0, dt)


@pytest.mark.unit
def test_window_sweep_checks_matching_times_and_mesh_inputs(tmp_path, monkeypatch):
    import sys

    from testing.dgtd.interface_matching import window_sweep
    from testing.dgtd.interface_matching.scattering import Case
    from testing.dgtd.interface_matching.scatter_batch import label

    root = tmp_path / "capture"
    for pml, count in ((None, 4), (8, 8), (12, 8)):
        argv = ["sweep", str(root), str(tmp_path), "--gpu", "0", "--factor", "64"]
        if pml:
            argv.extend(["--coarse-pml", str(pml)])
        monkeypatch.setattr(sys, "argv", argv)
        monkeypatch.setattr(window_sweep, "run", lambda _, jobs, sources: jobs)
        jobs = window_sweep.main()
        assert len(jobs) == count
        for key, job in jobs.items():
            case = Case(**job["case"])
            case.validate()
            dt = case.spacing / (299792458 * np.sqrt(3))
            times = window_sweep.cutoffs(64, dt, case.duration / 64)
            assert len(times) == 18 and max(times) == 21270
            assert list(times.values())[:4] == [1, 2, 4, 8]
            assert label(case) + "-" + job["method"] == key
            assert case.pml == (pml or 6)
            assert job["command"][-2:] == ["--gpu", "0"]
            if pml:
                assert job["command"][-4:-2] == ["--direction", case.direction]
        if pml:
            for direction in ("axial", "face"):
                monkeypatch.setattr(sys, "argv", [*argv, "--direction", direction])
                assert window_sweep.main() == {
                    k: v for k, v in jobs.items() if v["case"]["direction"] == direction
                }


@pytest.mark.unit
def test_split_coarse_acquisitions_retain_both_directions():
    from testing.dgtd.interface_matching.coarse_windows import batches
    from testing.dgtd.interface_matching.window_sweep import design, cutoffs

    assert list(batches(["first", "second"])) == [(8, None, "first"), (12, None, "second")]
    assert list(batches("abcd")) == [
        (8, "axial", "a"),
        (8, "face", "b"),
        (12, "axial", "c"),
        (12, "face", "d"),
    ]
    for names in ("abbc", "abc"):
        with pytest.raises(ValueError, match="distinct"):
            list(batches(names))
    for case in design(128, 12):
        dt = case.spacing / (299792458 * np.sqrt(3))
        times = cutoffs(128, dt, case.duration / 128)
        assert max(times) == int(np.ceil(case.duration / dt)) + 1
        assert len(times) == 26 and all(2**i in times.values() for i in range(8))


@pytest.mark.unit
def test_coarse_pml_and_doubling_use_mie_norm():
    from testing.dgtd.interface_matching.coarse_windows import differences

    def series(scales):
        n = len(scales)
        far = np.sqrt(np.asarray(scales)[:, None, None, None] / (4 * np.pi)) * np.ones((n, 2, 3, 1))
        return dict(
            pec_none=far,
            pec_none_inc=np.ones((n, 2, 1)),
            step=np.arange(n),
            frequency=np.arange(2),
            mie=np.ones((2, 3)) * 2,
            angle=np.arange(3),
        )

    data = differences([series([2, 4, 3]), series([1, 1, 1])], "none", [1, 2, 4])
    np.testing.assert_allclose(data.pml_pattern_change, np.repeat([0.5, 1.5, 1], 2))
    np.testing.assert_allclose(data.doubling_8.dropna(), [1, 1, 0.5, 0.5])
    np.testing.assert_allclose(data.doubling_12.dropna(), 0, atol=1e-14)
    np.testing.assert_allclose(data.error_8, np.repeat([0, 1, 0.5], 2), atol=1e-14)
    np.testing.assert_allclose(data.error_12, 0.5)


@pytest.mark.unit
@pytest.mark.parametrize("pml", [None, 8, 12])
def test_long_window_checks_full_prefix_array(tmp_path, monkeypatch, pml):
    from dataclasses import asdict

    from testing.dgtd.interface_matching import window_report, window_sweep
    from testing.dgtd.interface_matching.scatter_batch import label

    records, fields = {}, {}
    for case in window_sweep.design(2, pml):
        dt = case.spacing / (np.sqrt(3) * 299792458)
        plan = window_sweep.cutoffs(2, dt, case.duration / 2)
        far = np.ones((2, 3, 4, 2), complex)
        far[:, 1:] *= 1 + 0.5j
        inc = np.ones((2, 3, 3))
        rcs = 4 * np.pi * np.sum(abs(far) ** 2, axis=-1) / 3
        for method in ("none", "three-row"):
            k = label(case) + "-" + method
            folder = tmp_path / k
            folder.mkdir()
            np.savez(
                folder / "prefixes.npz",
                factor=[1, 2],
                steps=list(plan),
                far=far,
                incident=inc,
                rcs=rcs,
            )
            records[k] = dict(
                method=method, dt=dt, case=asdict(case), sha256={"prefixes.npz": "mock"}
            )
            fields[k] = dict(far=far[-1], incident=inc[-1], rcs=rcs[-1])
    monkeypatch.setattr(window_report, "load", lambda _: (records, fields))
    _, _, histories = window_report.checked(tmp_path, pml)
    assert set(histories) == set(records)
    if pml:
        with pytest.raises(ValueError, match="Missing pair"):
            window_report.checked(tmp_path, pml, "axial")
        all_runs = records
        for direction in ("axial", "face"):
            records = {k: q for k, q in all_runs.items() if q["case"]["direction"] == direction}
            assert set(window_report.checked(tmp_path, pml, direction)[2]) == set(records)
        records = all_runs
    np.savez(
        folder / "prefixes.npz", factor=[1, 2], steps=list(plan), far=far[:1], incident=inc, rcs=rcs
    )
    with pytest.raises(ValueError, match="Invalid far history"):
        window_report.checked(tmp_path, pml)


@pytest.mark.unit
def test_moving_peak_fit_keeps_other_probes_out_of_regression():
    from testing.dgtd.interface_matching.stock_moving_modes import fit

    rng = np.random.default_rng(7426)
    matrix = rng.normal(size=(5 * 30 + 96, 2))
    expected = np.array([1 + 3j, -7 + 4j])
    signal = matrix @ expected
    result, weights = fit(matrix, signal, 30)
    np.testing.assert_allclose(weights, expected)
    assert result["local_share"] == pytest.approx(1)
    assert result["other_relative_error"] < 1e-14
    signal[60:150] *= -1
    signal[-48:] *= 2
    metrics, weights = fit(matrix, signal, 30)
    np.testing.assert_allclose(weights, expected)
    assert metrics["other_relative_error"] == pytest.approx(2)
    assert metrics["random_volume_relative_error"] < 1e-14
    assert metrics["random_edge_relative_error"] == pytest.approx(0.5)
    assert metrics["local_share"] < 1
    matrix[:60, 1] = matrix[:60, 0]
    with pytest.raises(ArithmeticError, match="Unresolved pair"):
        fit(matrix, signal, 30)


@pytest.mark.unit
@pytest.mark.parametrize("n", [6, 18, 36])
def test_fine_verlet_residual_separates_window_and_midpoint(n):
    from testing.dgtd.interface_matching.stock_balance import separate
    from testing.dgtd.interface_matching.stock_fine import phases, unfold

    # Integrate a coupled oscillator with a distinct kick in every host step.
    # Only the midpoint receives a source. Neither component is periodic.
    k = np.array([[37.6, 4.0], [4.0, 22.0]])
    steps, tone = 113, 0.019
    rng = np.random.default_rng(72)
    source = rng.normal(size=(steps, 2))
    series = np.zeros((n * steps + 1, 2))
    for j in range(1, steps * n):
        kick = source[j // n] if j % n == n // 2 else 0
        series[j + 1] = 2 * series[j] - series[j - 1] + (kick - k @ series[j]) / n**2
    weight = phases(steps, 1, n, frequency=tone, start=11)
    values = np.einsum("ij,ijk->jk", weight, series[1:].reshape(steps, n, 2))
    _, x = unfold(values)
    d, residual, kick, ends, other = separate(x, x @ k.T, tone)
    np.testing.assert_allclose(other, 0, atol=3e-14)
    expected = -(weight[:, n // 2 - 1] @ source) / n
    np.testing.assert_allclose(kick, expected, atol=3e-14)
    # The singular bin on the host clock has the signed factor f - 1/T.
    assert d[-1] == pytest.approx((2 * n * np.sin(np.pi * (tone - 1) / n)) ** 2)
    assert np.linalg.norm(ends) > 1e-6
    np.testing.assert_allclose(residual[-1], expected + ends, atol=3e-14)
    with pytest.raises(ValueError, match="even clock"):
        separate(x[:-1], x[:-1], tone)


@pytest.mark.unit
def test_localized_fast_modes_are_orthogonal_in_electric_mass_coordinates():
    from testing.dgtd.interface_matching.stock_modes import solve, folded

    rng = np.random.default_rng(719)
    q, _ = np.linalg.qr(rng.normal(size=(64, 64)))
    values = np.r_[37.60, 37.61, np.linspace(1, 24, 62)]
    k = (q * values) @ q.T
    seed = q[:, 0] + (0.8 + 0.3j) * q[:, 1] + 0.01 * rng.normal(size=64)
    seed /= np.linalg.norm(seed)
    # Both nearby modes should survive refinement as separate directions.
    [(m, lam, modes, error)] = solve(lambda x: k @ x, seed, [55])
    assert m == 55 and error.max() < 1e-10
    np.testing.assert_allclose(lam, values[:2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(abs(modes @ q[:, :2]), np.eye(2), rtol=0, atol=1e-10)
    np.testing.assert_allclose(modes @ modes.T, np.eye(2), rtol=0, atol=1e-12)
    n, dt = 18, 4.814583003866175e-12
    observed = folded(lam, n, dt)
    np.testing.assert_allclose((2 * n * np.sin(np.pi * (observed * dt - 1) / n)) ** 2, lam)
    with pytest.raises(ArithmeticError, match="Unstable"):
        folded(np.array([4 * n**2]), n, dt)


@pytest.mark.unit
def test_fourier_curl_doubling_and_reversal():
    from testing.dgtd.interface_matching.echo_bound import powers, sample

    rng = np.random.default_rng(137)
    matrix = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    center = 0.025 * (matrix + matrix.conj().T)
    side = np.zeros_like(center)
    side[-2:, :2] = 0.04 * matrix[-2:, :2]
    identity = np.eye(len(center))
    z = np.exp(0.28 + 1.5j)
    b = center + z * side + side.conj().T / z
    step = np.block([[identity, -b], [b, identity - b @ b]])
    params = dict(local_norm=np.linalg.norm(center, 2), offset_norm=np.linalg.norm(side, 2))
    estimated = sample(center, side, params, 1.5, 0.28, 6)
    np.testing.assert_allclose(estimated, sample(center, side, params, 1.5, -0.28, 6), rtol=1e-12)
    for j, (c, p) in enumerate(powers(b, 6)):
        q = b @ p / 2
        fast = np.block([[c + q, -p], [p, c - q]])
        np.testing.assert_allclose(fast, np.linalg.matrix_power(step, 2**j), atol=1e-12)
        assert estimated[j] >= np.linalg.norm(fast, "fro")


@pytest.mark.unit
def test_trigonometric_interpolation_covers_unsampled_peak():
    from testing.dgtd.interface_matching.echo_bound import interpolation

    size, degree = 43, 16
    grid = 2 * np.pi * np.arange(size) / size
    delta = np.pi / size - grid

    def kernel(n):
        return np.sum(np.exp(1j * delta[:, None] * np.arange(n)), axis=1)

    weights = (
        kernel(size)
        * np.conj(kernel(size - 2 * degree))
        * np.exp(-1j * degree * delta)
        / (size - 2 * degree)
    )
    for m in range(-degree, degree + 1):
        values = np.exp(1j * m * grid)
        assert np.mean(weights * values) == pytest.approx(np.exp(1j * m * np.pi / size))
    assert np.mean(abs(weights)) <= interpolation(size, degree)
    with pytest.raises(ValueError, match="Insufficient"):
        interpolation(32, 16)


@pytest.mark.unit
def test_echo_bound_majorizes_between_angle_products():
    from testing.dgtd.interface_matching.echo_bound import echo_estimate, INNER, OUTER, sample

    a = np.array([[0.12, 0.015j], [-0.015j, -0.10]])
    shift = np.array([[0.0, 0.0], [0.035, 0.0]])
    params = dict(
        h=0.005,
        drive_norm=2,
        local_norm=np.linalg.norm(a, 2),
        offset_norm=np.linalg.norm(shift, 2),
        face_norm=0.01,
    )

    def grid(plan):
        s, size, power = plan
        return np.array(
            [sample(a, shift, params, 2 * np.pi * i / size, s, power) for i in range(size)]
        )

    outer, inner = grid(OUTER), grid(INNER)
    row, table = echo_estimate(params, outer, inner, 2048, 61440)
    assert row["beta"] < 2 and row["log10_impulse_bound"] < -10
    # Directly power the two shears at points outside the sample set.
    for angle in (0.037, 1.153, 3.571):
        z = np.exp(INNER[0] + 1j * angle)
        b = a + shift * z + shift.T / z
        unit = np.eye(len(a))
        step = np.block([[unit, -b], [b, unit - b @ b]])
        for t in table.itertuples():
            assert np.linalg.norm(np.linalg.matrix_power(step, t.m), 2) <= t.bound
    with pytest.raises(ValueError, match="Incomplete"):
        echo_estimate(params, outer[:-1], inner, 2048, 61440)


@pytest.mark.unit
def test_dense_stock_band_preserves_paired_angular_sampling(tmp_path):
    from testing.dgtd.interface_matching import stock_band, scattering

    for name in ("pec", "ghost"):
        (tmp_path / f"stock-{name}-standard-h8.npz").touch()
    assert len(stock_band.GRID) == 55 and len(stock_band.DENSE) == 51
    assert np.diff(stock_band.DENSE) == pytest.approx(25e6)
    np.testing.assert_array_equal(
        np.intersect1d(stock_band.GRID, scattering.FREQ), stock_band.ORIGINAL
    )
    for dg in stock_band.CLOCKS:
        jobs = stock_band.plan(tmp_path / "test", tmp_path, dg)
        assert [j["method"] for j in jobs.values()] == ["none", "three-row"] * 2
        for j in jobs.values():
            case = scattering.Case(**j["case"])
            assert case.stock and case.record == 8 and case.order == 2
            np.testing.assert_array_equal(j["frequencies_hz"], stock_band.GRID)
            assert j["command"][-2:] == ["--dg-courant", str(dg)]


@pytest.mark.unit
def test_dense_stock_band_uses_same_peak_and_all_frequencies():
    import pandas as pd
    from testing.dgtd.interface_matching.stock_band_report import CLOCKS, GRID, METHODS, summary

    data = []
    peaks = []
    for dg in CLOCKS:
        for j, method in enumerate(METHODS):
            error = np.full(len(GRID), 0.01)
            error[GRID == 4.175e9] = 0.1 * (j + 1)
            peaks.append(
                dict(
                    dg_courant=dg,
                    method=method,
                    target="pec",
                    local_peak_hz=4.177e9 if j else 4.512e9,
                    band_rms=0.01,
                    n=20,
                )
            )
            for target in ("pec", "ghost"):
                data.append(
                    pd.DataFrame(
                        dict(
                            frequency_hz=GRID,
                            target=target,
                            method=method,
                            dg_courant=dg,
                            error=error,
                            total_m2=2.0,
                        )
                    )
                )
    table = pd.concat(data, ignore_index=True)
    result = summary(table, pd.DataFrame(peaks))
    assert len(result) == 8 and (result.nearest_hz == 4.175e9).all()
    assert (result.worst_hz == 4.175e9).all()
    np.testing.assert_allclose(result.nearest_error, np.tile([0.1, 0.2], 4))
    expected = np.sqrt((50 * 0.01**2 + result.nearest_error**2) / 51)
    np.testing.assert_allclose(result.dense_rms, expected)
    with pytest.raises(AssertionError):
        summary(table.iloc[1:], pd.DataFrame(peaks))


@pytest.mark.parametrize("index", [4, 218])
def test_lossless_pulse_norms_cover_longer_uniform_tail(index):
    from testing.dgtd.interface_matching.echo_response import slow_norm

    wave = modal.Wave(cases()[index])
    q = wave.q
    for _, rows, _, _ in modal.variants(wave):
        bound = slow_norm(rows, q)
        assert wave.t * bound < 2
        # Form the entire matrix on an extended line in a different ordering.
        for tm in (True, False):
            width = 44
            c, m, r, b = np.vstack((rows, np.ones((width - 3, 4)))).T
            curl = np.zeros((2 * width, 2 * width), complex)
            for j in range(1, width):
                curl[2 * j - 2, 2 * j] = 1 / np.sqrt(c[j] * m[j - 1])
                curl[2 * j, 2 * j] = -1 / np.sqrt(c[j] * m[j])
                if not tm:
                    curl[2 * j + 1, 2 * j] = -1j * q * np.sqrt(r[j] / c[j])
            if tm:
                for j in range(width):
                    curl[2 * j, 2 * j + 1] = 1j * q * np.sqrt(b[j] / m[j])
            assert np.linalg.norm(curl, 2) <= bound
            assert np.linalg.norm(curl @ curl.conj().T, np.inf) <= bound**2 + 1e-14


def test_pulse_termination_estimate_includes_filtered_feedback_and_fit():
    from testing.dgtd.interface_matching.echo_response import fit_bound, response_bound
    from testing.dgtd.interface_matching.transient import advance_port, extract, march

    wave = modal.Wave(cases()[4])
    rows = REFERENCE
    # Single decoupled magnetic state with gain 2, hence K(t) = 4h.
    # Add a small delay to the second response to exercise the feedback.
    n, steps, alpha = 4, 62, 0.01
    h = wave.t / n
    original = np.broadcast_to(4 * h * np.eye(2), (n * steps, 2, 2)).astype(complex)
    other = original.copy()
    change = 1e-13
    other[3, 1, 0] += change
    other[3, 0, 1] += change
    bounds = response_bound(wave, rows, n, alpha, steps, 0.0, 4.0, change)
    port, drive = advance_port(original, rows, n, h, alpha, wave.q)
    moved, shifted = advance_port(other, rows, n, h, alpha, wave.q)
    assert 0 < abs(port - moved).max() < bounds["port_error"]
    assert 0 < abs(shifted - drive).max() < bounds["edge_error"]
    assert np.linalg.norm(drive, ord=2, axis=(1, 2)).max() <= bounds["drive_bound"]
    a, kicks = march(wave, steps, 18, rows, port)
    b, _ = march(wave, steps, 18, rows, moved)
    assert np.linalg.norm(kicks, ord=2, axis=(1, 2)).sum() <= bounds["kicks_bound"]
    planes = range(4, 9)
    r, inc, *_ = extract(wave, a, planes)
    perturbed, *_ = extract(wave, b, planes)
    fit = fit_bound(wave, planes, r, inc, bounds["dft_error"])
    assert 0 < np.linalg.norm(r - perturbed, 2) < fit["reflection_error"]
    with pytest.raises(ArithmeticError, match="incident-wave"):
        fit_bound(wave, planes, r, np.zeros_like(inc), bounds["dft_error"])
    with pytest.raises(ArithmeticError, match="Verlet"):
        response_bound(wave, rows, n, alpha, steps, 2.0, 4.0, change)
    with pytest.raises(ArithmeticError, match="Verlet"):
        response_bound(wave, rows, n, 1.0, steps, 0.0, 4.0, change)


def test_compiled_yee_pulse_signed_azimuth_and_six_normals():
    from types import SimpleNamespace
    from gprMax.dgtd.yee_storage import Storage
    from testing.dgtd.interface_matching.native_strip import evolve, normal
    from testing.dgtd.interface_matching.transient import march

    wave = modal.Wave(cases()[144])
    assert wave.kz < 0 < wave.ky
    steps, source, z = 80, 18, 377.0
    # Lossless integration of a mixture of both boundary currents. The full
    # study obtains the causal readout from the DG stack instead.
    port = np.tile([[1.1, 0.08j], [-0.08j, 1.1]], (steps, 1, 1))
    expected, impulses = march(wave, steps, source, REFERENCE, port)
    link = SimpleNamespace(lo=np.array([3, 3, 3]), hi=np.array([5, 5, 5]), background_id=0)
    shape = (9, 9, 9)
    ids = np.zeros((6, *shape), dtype=np.uint32)
    tables = []
    for magnetic, scale, components in ((False, z, ids[:3]), (True, 1 / z, ids[3:])):
        mass = Storage(link.lo, link.hi, shape, magnetic)
        fixed = mass.ids[mass.fraction != 1]
        row = np.array([[1.0, wave.t * scale, wave.t * scale, wave.t * scale, 0.0]])
        tables.append(mass.host_table(components, row, 0, fixed, np.empty(0, dtype=int)))
    coeff = SimpleNamespace(ID=ids, updatecoeffsE=tables[0], updatecoeffsH=tables[1])
    for axis in range(3):
        for sign in (1, -1):
            inputs = normal(axis, sign, steps + source + 2, link, coeff)
            measured, kicks = evolve(wave, steps, source, port, *inputs, coeff, sign, z)
            np.testing.assert_allclose(measured, expected, atol=5e-13, rtol=0)
            np.testing.assert_allclose(kicks, impulses, atol=5e-13, rtol=0)


@pytest.mark.parametrize("index", [4, 144, 192, 218])
def test_native_harmonic_reconstruction_from_reflection(index):
    from testing.dgtd.interface_matching.native_periodic import LENGTH, extend

    wave = modal.Wave(cases()[index])
    _, rows, _, _ = list(modal.variants(wave))[-1]
    # An arbitrary complex boundary operator makes this check independent
    # of the radiation solver. Both off-diagonal channels are nonzero.
    port = np.array([[0.75 + 0.3j, -0.025j], [0.012, 0.32 - 0.1j]])
    assembled = strip._solve(wave, rows, port, 16)
    r, _, _ = strip._fit(wave, assembled, range(4, 9))
    electric, magnetic, ex, hn = extend(wave, rows, r)
    np.testing.assert_allclose(electric[1:], assembled[: LENGTH - 1, :2], atol=1e-12, rtol=0)
    np.testing.assert_allclose(magnetic, assembled[:LENGTH, 2:4], atol=1e-12, rtol=0)
    np.testing.assert_allclose(ex, assembled[:LENGTH, 4], atol=1e-12, rtol=0)
    np.testing.assert_allclose(hn[1:], assembled[: LENGTH - 1, 5], atol=1e-12, rtol=0)


def test_pulse_sensitivity_keeps_cross_phase_and_controls_separate():
    import pandas as pd
    from testing.dgtd.interface_matching.pulse_limits import comparison

    data = []
    for mode in ("Uniform", "Combined"):
        for depth in (768, 2048):
            for source in (26, 18):
                data.append(
                    dict(
                        model=mode,
                        pol="TE",
                        depth=depth,
                        steps=512,
                        source=source,
                        co_re=0.01 if depth == 768 else 0,
                        co_im=0,
                        cross_re=0,
                        cross_im=(
                            1e-6
                            if mode == "Uniform"
                            else (1 if source == 26 else -1) * (0.1 if depth == 768 else 0.05)
                        ),
                        near_null=False,
                        tail_change=0.02,
                        moved_probes=0.01 if source == 26 else 0.03,
                        complex_error=0.04,
                    )
                )
    rows = pd.DataFrame(data)
    limits = comparison(rows, "Combined", "TE")
    assert limits["depth"] == pytest.approx(0.05)
    assert limits["source"] == pytest.approx(0.10)
    assert limits["planes"] == pytest.approx(0.03)
    assert limits["uniform"] == pytest.approx(1e-6)
    with pytest.raises(ValueError, match="paired sources"):
        comparison(rows.iloc[:-1], "Combined", "TE")


@pytest.mark.unit
@pytest.mark.parametrize("block", ["sham", "first", "second", "both"])
def test_experimental_mode_isolation_only_projects_incoming_and_outgoing_exchange(
    tmp_path, monkeypatch, block
):
    from types import SimpleNamespace
    from gprMax.dgtd.backends import OpenMP
    from testing.dgtd.interface_matching import stock_isolation as isolation

    # Dense, noncommuting test. Check both halves with a nonzero initial
    # state and a distinct mass at each volume and boundary coordinate.
    rng = np.random.default_rng(8911)
    masses = np.arange(1.0, 12.0)
    split = 8
    q, _ = np.linalg.qr(rng.normal(size=(11, 2)))
    v = q / np.sqrt(masses[:, None])
    dual = v.T * masses
    transfer = rng.normal(size=(11, 3))
    adjoint = transfer.T * masses / masses[split:, None]
    templates = (
        v.T[:, :split],
        v.T[:, split:],
        dual[:, :split],
        dual[:, split:],
        (adjoint @ v).T,
        dual @ transfer,
        0,
        0,
    )
    monkeypatch.setattr(isolation, "magnetic_modes", lambda *_: templates)
    fields = {k + c: np.zeros(1) for k in "EH" for c in "xyz"}
    link = SimpleNamespace(
        profile="three-row",
        outer_e_ids=np.arange(3),
        h_ids=np.arange(3),
        faraday_exterior=rng.normal(size=(3, 3)),
    )
    geometry = SimpleNamespace(link=link, strides=None, op=SimpleNamespace(size=split))
    grid = SimpleNamespace(iterations=1, dgtd_geometry=geometry, dt=0.2, **fields)
    initial = rng.normal(size=11)
    live = initial.copy()

    def values(prefix):
        return np.array([fields[prefix + c][0] for c in "xyz"])

    def write(prefix, x):
        for k, c in zip(x, "xyz", strict=True):
            fields[prefix + c][0] = k

    def half():
        live[:] += transfer @ ((grid.dt / 2) * (link.faraday_exterior @ values("E")))

    runtime = SimpleNamespace(
        state=live[:split],
        boundary_h=live[split:],
        graph=None,
        filter_readout=(True,),
        _outer_magnetic_half=half,
        write_h=lambda: write("H", adjoint @ live),
    )
    diag = isolation.Isolation(runtime, grid, OpenMP(1), None, block)
    keep = np.eye(len(masses)) - v @ np.diag(isolation.BLOCK[block]) @ dual
    expected = initial.copy()
    for j in range(2):
        e = rng.normal(size=3)
        write("E", e)
        impulse = transfer @ ((grid.dt / 2) * (link.faraday_exterior @ e))
        runtime._outer_magnetic_half()
        expected += keep @ impulse
        np.testing.assert_allclose(live, expected, rtol=0, atol=1e-13)
        np.testing.assert_allclose(diag.drive[j], dual @ impulse, rtol=0, atol=1e-13)
        if j == 0:
            runtime.write_h()
            np.testing.assert_allclose(values("H"), adjoint @ keep @ expected, rtol=0, atol=1e-13)
            np.testing.assert_allclose(diag.coordinate[0], dual @ expected, rtol=0, atol=1e-13)
            with pytest.raises(ValueError, match="Incomplete"):
                diag.save(tmp_path / "partial.npz")
    diag.save(tmp_path / "complete.npz")


@pytest.mark.unit
def test_pec_reference_has_correct_small_sphere_limit():
    from testing.dgtd.interface_matching.solid_angle import C, PI, RADIUS, reference

    # Retain the two dipoles at ka << 1. Their leading coefficients
    # have opposite signs and ratio 2, so back/forward power tends to 9.
    x = 0.002
    axes = ((1, 0, 0), (0, 1, 0))
    directions = ((1, 0, 0), (-1, 0, 0))
    rcs, total, _ = reference((x * C / (2 * PI * RADIUS),), axes, directions)
    assert total[0] / (PI * RADIUS**2 * x**4) == pytest.approx(10 / 3, rel=1e-5)
    assert rcs[0, 1] / rcs[0, 0] == pytest.approx(9, rel=2e-5)


@pytest.mark.unit
def test_pec_reference_rotates_with_the_incident_polarization():
    from testing.dgtd.interface_matching.solid_angle import reference
    from testing.validation.mie_pec import pec_sphere_bistatic_rcs

    f = (2e9, 5e9, 9.98e9)
    axes = np.array([[1, 0, 0], [0, 1, 0]])
    directions = np.array([[0, 1, 0], [0, 0, 1], [0, 3 / 5, 4 / 5], [1, 0, 0], [-1, 0, 0]])
    values, total, _ = reference(f, tuple(map(tuple, axes)), tuple(map(tuple, directions)))
    for i, freq in enumerate(f):
        for j, pol in enumerate(("parallel", "perpendicular")):
            expected = pec_sphere_bistatic_rcs(
                freq, 0.016, np.array([np.pi / 2, 0, np.pi]), polarisation=pol
            )
            np.testing.assert_allclose(values[i, [j, 3, 4]], expected, rtol=1e-9)
    np.testing.assert_allclose(values[:, 2], 0.36 * values[:, 0] + 0.64 * values[:, 1], rtol=2e-13)
    rotation = np.array([[2, -1, 2], [2, 2, -1], [-1, 2, 2]]) / 3
    other, area, _ = reference(
        f, tuple(map(tuple, axes @ rotation)), tuple(map(tuple, directions @ rotation))
    )
    np.testing.assert_allclose(other, values, rtol=2e-13)
    np.testing.assert_allclose(area, total, rtol=2e-13)


@pytest.mark.unit
@pytest.mark.parametrize("order,count", [(2, 28), (3, 24)])
def test_angular_convergence_only_changes_observation_grid(tmp_path, order, count):
    from testing.dgtd.interface_matching.angular_sweep import jobs_for

    for mesh in ["stock-pec-standard-h8.npz", "coarse-pec-standard-h5.npz"]:
        (tmp_path / mesh).touch()
    jobs = jobs_for(tmp_path / "trial", tmp_path, 0, order, [24, 36])
    assert len(jobs) == count
    for name, job in jobs.items():
        if job["method"] == "none":
            other = jobs[name.removesuffix("-none") + "-three-row"]
            assert other["case"] == job["case"]
        if job["case"]["quadrature"] == 24:
            other = jobs[name.replace("-q24-", "-q36-")]
            assert other["case"] == dict(job["case"], quadrature=36)
            assert other["method"] == job["method"]
    with pytest.raises(ValueError, match="Duplicate"):
        jobs_for(tmp_path / "trial", tmp_path, 0, order, [24, 24])
