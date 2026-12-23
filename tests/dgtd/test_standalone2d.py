"""TM and TE triangular Maxwell checks from the numerical flux to public scenes."""

from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.sparse.linalg import expm_multiply

import gprMax as g
from gprMax.dgtd import _RegionSpec
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.evolution2d import Evolution2D
from gprMax.dgtd.monitors2d import LineSources
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.dgtd.stepping2d import PlanarStepper
from gprMax.materials import Material
from gprMax.mode2d import mode2d_geometry

requires_gmsh = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


def _pair(family, method, p=2):
    tri = np.array([[0, 1, 2], [2, 1, 3]])
    mesh = SimpleNamespace(
        points=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        tri=tri,
        tri_nodes=tri,
        bary=np.eye(3),
        geometry_order=1,
        edge=np.array([[0, 1], [1, 3], [3, 2], [2, 0]]),
        edge_group=["pec"] * 4,
        tri_group=["free_space"] * 2,
    )
    spec = _RegionSpec(
        None,
        solid_cad={},
        order=p,
        time_integrator=method,
        mode=mode2d_geometry("2D " + family + "z"),
        bounds=((0, 0, 0), (1, 1, np.inf)),
    )
    return DGOperator2D(mesh, spec, [Material(0, "free_space")], {}, 1.0, 1.0)


@pytest.mark.parametrize("family", ["TM", "TE"])
@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_energy_and_integrated_source(family, p):
    for method in ("rk4", "verlet"):
        op = _pair(family, method, p)
        mass = np.kron(block_diag(*op.mass), np.eye(3))
        work = mass @ op.curl
        power = np.linalg.eigvalsh(work + work.T)
        assert power[-1] < 2e-12
        if method == "verlet":
            assert power[0] > -2e-12
        else:
            assert power[0] < -1e-3

    # The source lies on a shared trace. Test its integral, not the peak node.
    kind = g.HertzianDipole if family == "TM" else g.MagneticDipole
    src = kind(p1=(0.5, 0.5, np.inf), polarisation="z", waveform_id="drive")
    wave = SimpleNamespace(calculate_value=lambda t, dt: 2.5)
    load = LineSources(op, [src], {"drive": wave}, 0.01)
    rhs = np.zeros((2, op.n, 3))
    load.add(rhs, 0.0)
    np.testing.assert_allclose((op.mass @ rhs).sum(axis=1)[:, op.scalar], [-1.25, -1.25])
    with pytest.raises(ValueError, match="inactive"):
        LineSources(op, [kind((0.5, 0.5, np.inf), "x", "drive")], {"drive": wave}, 0.01)


@pytest.mark.parametrize("family", ["TM", "TE"])
@pytest.mark.parametrize("method,order", [("rk4", 4), ("ab3", 3), ("lts-ab3", 3)])
def test_time_order_with_auxiliary_states(family, method, order):
    op = _pair(family, method)
    rates = np.zeros_like(op.uv)
    rates[1, :, 0] = 2
    rates[:, :, 1] = 0.75
    op.pml_nodes[:] = True
    system = Evolution2D(op, rates)
    x = np.zeros(system.size)
    x[: op.size] = np.random.default_rng(55).normal(size=op.size)
    final = expm_multiply(0.3 * system.matrix, x)
    errors = []
    for steps in (48, 96):
        strides = {"rk4": None, "ab3": [1, 1], "lts-ab3": [1, 4]}[method]
        ticks = 4 if method == "lts-ab3" else 1
        plan = SimpleNamespace(
            dt=0.3 / steps, ticks=ticks, strides=None if strides is None else np.array(strides)
        )
        stepper = PlanarStepper(OpenMP(1), system, (), plan)
        stepper.state[:] = x
        for _ in range(steps // ticks):
            stepper.step()
        errors.append(np.linalg.norm(stepper.state - final))
    assert errors[1] < errors[0] / 2 ** (order - 0.5)


def test_mode_contract():
    lo = (0.0, 0.0, 0.0)
    region = g.DGTDDomain(lo, (1.0, np.inf, 1.0))
    region.add(g.DGTDMesh(max_frequency=1e9))
    assert region.make_spec().mode.mode == "2D TMy"
    assert region.make_spec(mode="TE").mode.mode == "2D TEy"
    with pytest.raises(ValueError, match="infinite"):
        region.make_spec(mode="3D")
    for bad in ((1.0, np.inf, np.inf), (1.0, -np.inf, 1.0), (np.nan, 1.0, 1.0)):
        with pytest.raises(ValueError, match="bounds"):
            g.DGTDDomain(lo, bad)
    with pytest.raises(ValueError, match="inf"):
        g.DGTDDomain(lo, (1.0, 1.0, 1.0)).make_spec(mode="TM")
    with pytest.raises(ValueError, match="invariant axis"):
        g.SubGridDGTD(lo, (1.0, 1.0, np.inf)).make_spec(host_mode="2D TEy")
    with pytest.raises(ValueError, match="only available in 3D"):
        g.SubGridDGTD(lo, (1.0, 1.0, np.inf), interface_matching="broadband-phase").make_spec()


def _scene(family, axis, method="lts-ab3", *, dispersion=False, refine=False):
    w = "xyz".index(axis)

    def point(u, v):
        return tuple(np.roll([u, v, np.inf], w + 1))

    scene = g.Scene()
    scene.add(g.DomainMode(mode=family))
    scene.add(g.TimeWindow(time=1.4e-9))
    lo, hi = (0.0, 0.0, 0.0), point(0.22, 0.16)
    region = g.DGTDDomain(lo, hi)
    region.add(g.DGTDMesh(max_frequency=1.5e9, geometry_order=2, max_size=0.028))
    region.add(
        g.DGTDSolver(field_order=2, time_integrator=method, mesh_refinement=refine, lts_levels=3)
    )
    if dispersion:
        for i in range(3):
            region.add(g.Material(id=f"a{i}", er=2 + i, se=0.002, mr=1, sm=0))
        region.add(g.AddDebyeDispersion(poles=1, er_delta=[2], tau=[4e-11], material_ids=["a0"]))
        region.add(
            g.AddLorentzDispersion(
                poles=1, er_delta=[1], omega=[2e9], delta=[3e8], material_ids=["a1"]
            )
        )
        region.add(g.AddDrudeDispersion(poles=1, omega=[1e9], alpha=[3e8], material_ids=["a2"]))
        region.add(g.Box(p1=lo, p2=hi, material_ids=["a0", "a1", "a2"]))
    region.add(g.PMLThickness(thickness_m=0.025))
    region.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
    kind = g.HertzianDipole if family == "TM" else g.MagneticDipole
    region.add(kind(p1=point(0.07, 0.08), polarisation=axis, waveform_id="pulse"))
    region.add(g.Rx(p1=point(0.13, 0.08), id="probe"))
    scene.add(region)
    return scene


def _run(path, scene, **kwargs):
    g.run(scenes=[scene], outputfile=path, log_level=40, hide_progress_bars=True, **kwargs)
    with h5py.File(path.with_suffix(".h5")) as h5:
        dg = h5["dgtd"]
        assert dg.attrs["spatial_dimension"] == 2
        assert dg["final_fields"].shape == (dg.attrs["triangles"], 6, 3)
        assert dg.attrs["pml_thickness_m"][0:3].min() == 0
        fields = list(dg.attrs["field_components"])
        traces = h5["rxs/rx1"]
        for name in traces:
            if name not in fields:
                assert not traces[name][:].any()
        return np.asarray([traces[name][:] for name in fields])


@requires_gmsh
@pytest.mark.integration
@pytest.mark.parametrize("family", ["TM", "TE"])
def test_rotated_solutions(tmp_path, family):
    results = [_run(tmp_path / a, _scene(family, a)) for a in "xyz"]
    assert np.max(abs(results[0])) > 0
    for rotated in results[1:]:
        np.testing.assert_allclose(
            rotated, results[0], rtol=1e-9, atol=np.max(abs(results[0])) * 1e-11
        )


@requires_gmsh
@pytest.mark.integration
def test_amr_scan_snapshot_and_stopping(tmp_path):
    scene = _scene("TM", "z", refine=True)
    region = scene.dgtd_domain
    region.solver = replace(
        region.solver,
        convergence=g.DGTDConvergence(
            frequencies=(1e9,),
            interval=1e-10,
            min_time=1e-9,
        ),
    )
    scene.add(g.SrcSteps(p1=(0.01, 0, 0)))
    scene.add(g.RxSteps(p1=(0.01, 0, 0)))
    region.add(g.RxArray(p1=(0.08, 0.07, np.inf), p2=(0.1, 0.07, np.inf), dl=(0.01, 0, 0)))
    region.add(
        g.Snapshot(
            p1=(0.0, 0.0, 0.0),
            p2=(0.22, 0.16, np.inf),
            dl=(0.01, 0.01, 0.0),
            iterations=1,
            filename="snap",
            fileext=".h5",
        )
    )
    g.run(
        scenes=[scene],
        n=2,
        geometry_fixed=True,
        outputfile=tmp_path / "scan",
        log_level=40,
        hide_progress_bars=True,
    )
    for i in (1, 2):
        with h5py.File(tmp_path / f"scan{i}.h5") as h:
            assert h.attrs["nrx"] == 4
            assert h["rxs/rx1"].attrs["Position"][0] == pytest.approx(0.13 + 0.01 * (i - 1))
            assert h["dgtd/line_sources/src1"].attrs["Position"][0] == pytest.approx(
                0.07 + 0.01 * (i - 1)
            )
            assert len(h["dgtd/convergence/field_energy_J_per_m"]) > 0
            assert h["dgtd/mesh_refinement/pass_1"].attrs["samples"] > 0
    with h5py.File(next(tmp_path.rglob("snap.h5"))) as h:
        assert h["Ez"].shape == (22, 16, 1)
        assert not h["Hz"][:].any()


@requires_gmsh
@pytest.mark.integration
@pytest.mark.parametrize("family", ["TE", "TM"])
def test_poles_and_conductivity(tmp_path, family):
    traces = _run(tmp_path / "loss", _scene(family, "z", "rk4", dispersion=True))
    assert np.isfinite(traces).all() and np.max(abs(traces)) > 0


@requires_gmsh
@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("family,method", [("TM", "rk4"), ("TE", "lts-ab3")])
def test_device_equivalence(tmp_path, gpu_device, family, method):
    def run(name, gpu):
        return _run(tmp_path / name, _scene(family, "z", method, dispersion=True), gpu=gpu)

    expected, actual = run("cpu", None), run("cuda", [gpu_device])
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=np.max(abs(expected)) * 1e-10)


@requires_gmsh
@pytest.mark.integration
@pytest.mark.parametrize("family,method", [("TE", "rk4"), ("TM", "lts-ab3")])
def test_metal_equivalence(tmp_path, metal_dgtd_device, family, method):
    expected = _run(tmp_path / "cpu", _scene(family, "z", method, dispersion=True))
    actual = _run(
        tmp_path / "metal",
        _scene(family, "z", method, dispersion=True),
        metal=True,
        gpu_precision="single",
    )
    for host, device in zip(expected, actual):
        np.testing.assert_allclose(device, host, rtol=2e-3, atol=np.max(abs(host)) * 2e-4)
