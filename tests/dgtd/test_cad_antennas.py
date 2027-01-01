"""The two downloadable CAD antennas build their own mesh and source."""

import runpy
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from tests.dgtd.gmsh_support import require_gmsh

ROOT = Path(__file__).resolve().parents[2]
ANTENNAS = ("loop_antenna", "siw_slot_antenna")


@pytest.mark.unit
@pytest.mark.parametrize("name", ANTENNAS)
def test_antenna_downloads_and_samples(name):
    folder = ROOT / "examples" / "dgtd" / name
    guide = (ROOT / "docs/source/DGTD_antennas.rst").read_text(encoding="utf-8")
    assert "__main__" not in (folder / "run.py").read_text(encoding="utf-8")
    for filename in (
        "run.py",
        "README.md",
        "result.png",
        "geometry.png",
        "reflection.csv",
        "cuts.csv",
        "comparison.png",
        "far_field.png",
        "comsol_cuts.csv",
        "dgtd_tuned.csv",
        "comsol_tuned.csv",
    ):
        assert (folder / filename).stat().st_size > 0
        assert f"../../examples/dgtd/{name}/{filename}" in guide
    spec = np.genfromtxt(folder / "reflection.csv", delimiter=",", names=True)
    assert np.all(np.diff(spec["frequency_hz"]) > 0)
    s11 = spec["S11_real"] + 1j * spec["S11_imag"]
    assert np.isfinite(s11).all()
    if name == "loop_antenna":
        z = spec["R_ohm"] + 1j * spec["X_ohm"]
        np.testing.assert_allclose(s11, (z - 50) / (z + 50), atol=1e-8)

    cuts = np.loadtxt(folder / "cuts.csv", skiprows=1, delimiter=",")
    np.testing.assert_array_equal(cuts[:, 0], np.arange(-180, 181, 3))
    assert cuts.shape[1] == 7
    assert np.isfinite(cuts).all()
    # Both vertical cuts measure the same directions at the poles.
    poles = cuts[[0, 60, 120], 1:]
    np.testing.assert_allclose(poles[:, :3], poles[:, 3:], atol=1e-7)
    np.testing.assert_allclose(poles[0], poles[-1], atol=1e-7)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("name", ANTENNAS)
def test_download_builds_without_other_example_files(name, tmp_path, monkeypatch):
    pytest.importorskip("OCP")
    require_gmsh()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "pyvista", None)
    script = tmp_path / "run.py"
    shutil.copyfile(ROOT / "examples" / "dgtd" / name / script.name, script)
    monkeypatch.setattr(
        sys, "argv", [str(script), "--geometry-only", "--output", str(tmp_path)]
    )
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(script))
    assert stopped.value.code == 0
    assert (tmp_path / "geometry.png").is_file()
    assert (tmp_path / f"{name}.dgtd.msh").is_file()
    if name == "siw_slot_antenna":
        with h5py.File(tmp_path / "microstrip.modes.h5") as file:
            port = file["ports/1"]
            freq = port["frequencies"][:]
            band = (freq >= 8e9) & (freq <= 12e9)
            index = port["neff"][:][band, 0]
            # Losing the internal strip leaves a hollow guide with a cutoff.
            assert len(index) >= 81
            assert np.all((1 < index.real) & (index.real < np.sqrt(4.3)))
            assert np.all(index.imag < 0)


@pytest.mark.unit
@pytest.mark.parametrize("name", ANTENNAS)
def test_tuned_comparison(name, tmp_path, monkeypatch):
    folder = ROOT / "examples" / "dgtd" / name
    for solver in ("dgtd", "comsol"):
        samples = np.genfromtxt(folder / f"{solver}_tuned.csv", delimiter=",", names=True)
        freq = samples["frequency_hz"]
        assert np.all(np.diff(freq) > 0)
        s = samples["S11_real"] + 1j * samples["S11_imag"]
        assert np.isfinite(s).all()
        if name == "loop_antenna":
            z = samples["R_ohm"] + 1j * samples["X_ohm"]
            np.testing.assert_allclose(s, (z - 50) / (z + 50), atol=1e-8)
        else:
            assert np.max(np.abs(freq - 10e9)) == 2e9
        assert abs(freq[np.argmin(abs(s))] - np.mean(freq[[0, -1]])) < 0.05 * np.ptp(freq)
    script = folder.parent / "_shared" / "plot_antenna_comparison.py"
    output = tmp_path / "comparison.png"
    monkeypatch.setattr(sys, "argv", [str(script), name, "--output", str(output)])
    runpy.run_path(str(script))
    assert output.read_bytes().startswith(b"\x89PNG")


@pytest.mark.unit
@pytest.mark.parametrize("name", ANTENNAS)
def test_tuned_far_field(name, tmp_path, monkeypatch):
    folder = ROOT / "examples" / "dgtd" / name
    frequencies = (2.5, 3, 3.125, 3.5) if name == "loop_antenna" else (9, 10, 10.18, 11)
    columns = [f"{plane}_{f:g}GHz_dBi" for plane in ("xz", "yz") for f in frequencies]
    path = folder / "comsol_cuts.csv"
    assert path.read_text().splitlines()[0].split(",") == ["angle_deg", *columns]
    cuts = np.loadtxt(path, skiprows=1, delimiter=",")
    assert cuts.shape == (121, len(columns) + 1)
    assert np.isfinite(cuts).all()
    np.testing.assert_array_equal(cuts[:, 0], np.arange(-180, 181, 3))
    xz, yz = np.split(cuts[:, 1:], 2, axis=1)
    np.testing.assert_allclose(xz[::60], yz[::60], atol=1e-7)
    np.testing.assert_allclose(cuts[0, 1:], cuts[-1, 1:], atol=1e-7)
    script = folder.parent / "_shared" / "plot_antenna_comparison.py"
    output = tmp_path / "far_field.png"
    monkeypatch.setattr(sys, "argv", [str(script), name, "--far-field", "--output", str(output)])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(script))
    assert stopped.value.code == 0
    assert output.read_bytes().startswith(b"\x89PNG")
