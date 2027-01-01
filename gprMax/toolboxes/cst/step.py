"""Explicit import and verification of a named, global CST STEP export.

CST writes one product for an entire flat model, with the actual shape names
on the manifold entities. A disconnected CST solid has several such entities
with the same name. STEP does not encode CST's electrical material definitions.
"""

import json
import os
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gprMax.cad import CADGeometry

from .coordinates import SolidFrame
from .geometry import Solid


def _shapes(path):
    from gprMax.cad import occ

    # Check the optional dependency before accessing its STEP classes.
    # isort: split
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.StepShape import (
        StepShape_ManifoldSolidBrep,
        StepShape_ShellBasedSurfaceModel,
    )

    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f"Cannot read STEP file {path}")
    model = reader.StepModel()
    groups = defaultdict(list)
    items = (StepShape_ManifoldSolidBrep, StepShape_ShellBasedSurfaceModel)
    if reader.TransferRoots() != 1:
        raise ValueError("Expected a flat global CST STEP export. Use STEPGeometry for assemblies.")
    root = reader.OneShape()
    for i in range(1, model.NbEntities() + 1):
        entity = model.Value(i)
        if not isinstance(entity, items):
            continue
        raw = entity.Name().ToCString()
        component, sep, part = raw.rpartition("|")
        if not sep or not component or not part:
            raise ValueError(f"Missing CST component and solid name on STEP entity {raw!r}")
        name = component.replace("|", "/") + ":" + part
        if not reader.TransferOne(i):
            raise ValueError(f"Could not import STEP shape {name!r}")
        groups[name].append(reader.Shape(reader.NbShapes()))
    if not groups:
        raise ValueError("No named bodies found. Enable CST STEP attributes on export.")
    # Reject assemblies, missing surfaces and unexpected placements instead
    # of guessing by file order, colour, nearest centroid or bounding box.
    combined = occ.compound(s for group in groups.values() for s in group)
    if not np.allclose(occ.bounds(root), occ.bounds(combined), atol=1e-6, rtol=1e-10) or any(
        sum(1 for _ in occ.parts(root, kind)) != sum(1 for _ in occ.parts(combined, kind)) for kind in ("Solid", "Face")
    ):
        raise ValueError("Expected a complete STEP export in CST global coordinates")
    for name, parts in groups.items():
        yield name, occ.compound(parts)


def _measurements(name, entry, geom):
    """Match SI measurements, including CST's two-sided convention for sheets."""
    if isinstance(entry, dict):
        for field, value in (
            ("volume_m3", geom.volume),
            ("area_m2", geom.area),
            ("cst_area_m2", geom.area + geom.sheet_area),
        ):
            if field not in entry:
                continue
            reference = entry[field]
            if (
                isinstance(reference, bool)
                or not isinstance(reference, (float, int))
                or not np.isfinite(reference)
                or reference < 0
            ):
                raise ValueError(f"Invalid CST {field} for {name!r}")
            yield field, value, reference


def _material(name, entry, geom=None):
    """A CST measurement can catch a valid STEP solid representing the wrong region."""
    if geom is not None:
        # The shapes in STEP may approximate twisted or helical surfaces.
        # A sheet (zero volume) must always remain a sheet, at any scale.
        for field, value, reference in _measurements(name, entry, geom):
            if not np.isclose(value, reference, rtol=2e-3, atol=0):
                raise ValueError(
                    f"STEP {field} mismatch for {name!r}. CST reported {reference:.9g}, "
                    f"STEP measured {value:.9g}. Check the export and the material map."
                )
    if isinstance(entry, dict):
        entry = entry.get("material")
    if not isinstance(entry, str) or not entry.strip():
        raise ValueError(f"Expected a final CST material name for STEP body {name!r}")
    return entry


def _mapping(materials, bodies):
    if isinstance(materials, (str, Path)):
        materials = json.loads(Path(materials).read_text(encoding="utf-8-sig"))
    if not isinstance(materials, dict) or not all(isinstance(key, str) for key in materials):
        raise ValueError("Provide the final CST name-to-material mapping for the STEP file")
    flags = [isinstance(record, dict) and "active" in record for record in materials.values()]
    if any(flags) and (not all(flags) or any(type(record["active"]) is not bool for record in materials.values())):
        raise ValueError("A final STEP simulation selection needs a boolean active field on every body")
    if materials.keys() != bodies.keys():
        raise ValueError(
            f"STEP material map mismatch. Missing {sorted(bodies.keys() - materials.keys())}, "
            f"unknown {sorted(materials.keys() - bodies.keys())}"
        )
    return materials, all(flags)


def read_step(path, materials):
    """Read CST WriteAll STEP with explicit material names and optional SI measurements."""
    solids, _ = read_step_selection(path, materials)
    return solids


def _frame(record, name):
    """Read a solid coordinate system. STEP only preserves the global geometry."""
    data = record.get("frame") if isinstance(record, dict) else None
    if data is None:
        return None
    message = f"Expected a finite origin in metres and a nonsingular frame basis for {name!r}"
    try:
        origin = np.asarray(data["origin"], float)
        basis = np.asarray(data["basis"], float)
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(message) from exc
    if (
        origin.shape != (3,)
        or basis.shape != (3, 3)
        or not np.isfinite(origin).all()
        or not np.isfinite(basis).all()
        or np.linalg.matrix_rank(basis) != 3
    ):
        raise ValueError(message)
    return SolidFrame(tuple(origin), tuple(map(tuple, basis)))


def read_step_selection(path, materials):
    """Return the solids and whether their simulation flags came from the export."""
    bodies = dict(_shapes(path))
    materials, selected = _mapping(materials, bodies)
    result = {}
    for name, shape in bodies.items():
        geom = CADGeometry.from_shape(shape)
        material = _material(name, materials[name], geom)
        active = materials[name]["active"] if selected else True
        record = materials[name]
        bounds = record.get("use_for_bounds", True) if isinstance(record, dict) else True
        if type(bounds) is not bool:
            raise ValueError(f"Expected a boolean use_for_bounds field for {name!r}")
        result[name] = Solid(
            name,
            material,
            *geom.bounds,
            kind="cad",
            geometry=geom,
            active=active,
            use_for_bounds=bounds,
            frame=_frame(record, name),
        )
    return result, selected


def _write_bodies(path, objects):
    """Label the STEP entities via OCCT's transfer map, independent of shape order."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPConstruct import STEPConstruct
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.StepShape import StepShape_ShellBasedSurfaceModel
    from OCP.TCollection import TCollection_HAsciiString

    from gprMax.cad import occ

    pieces = []
    for name, shape in objects.items():
        component, _, local = name.rpartition(":")
        if not component or not local or "|" in name:
            raise ValueError(f"Cannot export ambiguous CST body name {name!r}")
        label = component.replace("/", "|") + "|" + local
        for item in (*occ.parts(shape, "Solid"), *occ.free_faces(shape)):
            pieces.append((item, label))
    writer = STEPControl_Writer()
    if writer.Transfer(occ.compound(s for s, _ in pieces), STEPControl_AsIs) != IFSelect_RetDone:
        raise ValueError("Failed to transfer CST objects to STEP")
    process = writer.WS().TransferWriter().FinderProcess()
    for shape, label in pieces:
        item = STEPConstruct.FindEntity_s(process, shape)
        if item is None:
            raise ValueError(f"Cannot label STEP geometry for {label}")
        item.SetName(TCollection_HAsciiString(label))

    # Standalone faces are wrapped in a shell-based surface model. CST
    # stores the name on the enclosing model, so label that entity too.
    model = writer.Model()
    for i in range(1, model.NbEntities() + 1):
        entity = model.Value(i)
        if not isinstance(entity, StepShape_ShellBasedSurfaceModel):
            continue
        labels = set()
        for j in range(1, entity.NbSbsmBoundary() + 1):
            boundary = entity.SbsmBoundaryValue(j)
            shell = boundary.OpenShell() or boundary.ClosedShell()
            labels.update(shell.CfsFacesValue(k).Name().ToCString() for k in range(1, shell.NbCfsFaces() + 1))
        if len(labels) != 1 or "" in labels:
            raise ValueError("Cannot identify the owner of a STEP sheet")
        entity.SetName(TCollection_HAsciiString(labels.pop()))
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise OSError(f"Could not write {path}")


def write_step(project, path, *, resolved=False):
    """Export named bodies and measured materials, verifying before publication."""
    return write_solids(project.resolved_solids() if resolved else project.solids, path)


def write_solids(solids, path):
    """Export the same set of solids as the inspection report."""
    path = Path(path)
    if path.suffix.casefold() not in (".step", ".stp"):
        raise ValueError("Use a .step or .stp extension for the geometry export")
    mapping = path.with_suffix(".materials.json")
    for target in (path, mapping):
        if target.exists():
            raise FileExistsError(target)
    if not solids:
        raise ValueError("No CST objects to export")
    shapes, records = {}, {}
    for name, solid in solids.items():
        cad = solid.cad()
        shapes[name] = cad.shape()
        records[name] = dict(
            material=solid.material,
            frame=asdict(solid.frame) if solid.frame is not None else None,
            active=solid.active,
            use_for_bounds=solid.use_for_bounds,
            area_m2=cad.area,
            volume_m3=cad.volume,
        )
    with TemporaryDirectory(dir=path.parent) as temp:
        output = Path(temp) / path.name
        sidecar = Path(temp) / mapping.name
        _write_bodies(output, shapes)
        sidecar.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        imported = read_step(output, sidecar)
        for name, solid in imported.items():
            if not np.allclose(solid.geometry.bounds, [solids[name].lo, solids[name].hi], atol=1e-7, rtol=1e-7):
                raise ValueError(f"STEP placement changed for {name}")
        # Only link completed, validated files. Never clobber an existing export.
        os.link(output, path)
        try:
            os.link(sidecar, mapping)
        except OSError:
            path.unlink()
            raise
    return path, mapping


def _check_record(solid, geom, record):
    """Report differences without replacing any settings in the project."""
    material = _material(solid.name, record)
    result = dict(reference_material=material, material_match=material == solid.material)
    for key, value, expected in _measurements(solid.name, record, geom):
        label = "cst_" + key.removeprefix("cst_")
        if key == "area_m2" and "cst_area_m2" in record:
            label = "single_sided_area_m2"
        result[label + "_error"] = abs(value - expected)
    if isinstance(record, dict):
        for flag in ("active", "use_for_bounds"):
            if flag in record:
                if type(record[flag]) is not bool:
                    raise ValueError(f"Expected a boolean {flag} field for {solid.name!r}")
                result[flag + "_match"] = record[flag] == getattr(solid, flag)
        if "frame" in record:
            expected = _frame(record, solid.name)
            actual = solid.frame
            result["frame_present_match"] = (actual is None) == (expected is None)
            if actual is not None and expected is not None:
                result["frame_origin_error_m"] = float(np.linalg.norm(np.subtract(actual.origin, expected.origin)))
                result["frame_basis_max_error"] = float(np.abs(np.subtract(actual.basis, expected.basis)).max())
    return result


def compare_step(project, path, *, materials=None, intersection=False, intersection_tolerance=0):
    """Compare CAD measures in SI units, optionally intersecting each pair.

    The optional extra tolerance in metres applies only to this comparison
    of two separately fitted surfaces. It never changes the imported body.
    A companion material map adds the assigned medium and any measurements
    recorded by CST. Entity counts are diagnostic as STEP may split seams.
    """
    from gprMax.cad import occ

    if not np.isfinite(intersection_tolerance) or intersection_tolerance < 0:
        raise ValueError("Expected a finite, non-negative STEP intersection tolerance in metres")
    if intersection_tolerance and not intersection:
        raise ValueError("STEP intersection tolerance requires intersection=True")
    bodies = dict(_shapes(path))
    if materials is not None:
        materials, _ = _mapping(materials, bodies)

    def counts(item):
        return {
            key: sum(1 for _ in occ.parts(item, kind))
            for key, kind in (("faces", "Face"), ("edges", "Edge"), ("vertices", "Vertex"))
        }

    result = {}
    for name in sorted(project.solids.keys() | bodies.keys()):
        if name not in project.solids:
            result[name] = {"missing": "history"}
            continue
        if name not in bodies:
            result[name] = {"missing": "step"}
            continue
        shape = bodies[name]
        dim = occ.dimension(shape)
        measure, centre = occ.properties(shape, dim)
        actual = project.solids[name].cad()
        rebuilt = actual.shape()
        history_counts, step_counts = counts(rebuilt), counts(shape)
        result[name] = {
            "dimension_match": actual.dimension == dim,
            "entity_counts_match": history_counts == step_counts,
            "history_entities": history_counts,
            "step_entities": step_counts,
            "max_bound_error_m": float(np.abs(occ.bounds(shape) / 1000 - actual.bounds).max()),
            "centroid_error_m": float(np.linalg.norm(centre / 1000 - actual.centroid)),
            "volume_error_m3": abs(actual.volume - (measure * 1e-9 if dim == 3 else 0)),
            "area_error_m2": abs(actual.area - occ.properties(shape, 2)[0] * 1e-6),
        }
        if materials is not None:
            result[name].update(_check_record(project.solids[name], actual, materials[name]))
        if intersection and actual.dimension == dim:
            if intersection_tolerance:
                result[name]["intersection_tolerance_m"] = intersection_tolerance
            first, second = occ.components(rebuilt), occ.components(shape)
            for degree, a, b in zip((3, 2), first, second):
                if a is None and b is None:
                    continue
                key = ("sheet_" if dim == 3 and degree == 2 else "") + "relative_symmetric_difference"
                if a is None or b is None:
                    result[name][key] = 1.0
                    continue
                common = occ.boolean(
                    "intersect", a, [b], simplify=False, tolerance=intersection_tolerance * 1000
                ).Shape()
                shared = occ.properties(common, degree)[0] if occ.dimension(common) == degree else 0.0
                x, y = occ.properties(a, degree)[0], occ.properties(b, degree)[0]
                # With coincident surfaces OCCT can keep either whole
                # operand. The difference must still be at least |x-y|.
                result[name][key] = max(abs(x - y), x + y - 2 * shared) / max(x, y)
    return result
