"""Project curve items along target surface normals, or imprint the surface."""

import math

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.Geom import Geom_Plane
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane
from OCP.GeomProjLib import GeomProjLib
from OCP.TopAbs import TopAbs_REVERSED

from gprMax.cad import occ

from . import bending, wrapping
from .curve_trim import _as_item
from .profiles import Curve, _reverse
from .topology import (
    _at_centres,
    centre,
    distance,
    endpoints,
    half_length_parameter,
    normal,
)


def _flat(edge, plane):
    curve = BRepAdaptor_Curve(edge)
    if curve.GetType() == GeomAbs_Line:
        points = endpoints(edge)
        n = np.array(plane.Axis().Direction().Coord())
        height = (points - np.array(plane.Location().Coord())) @ n
        a, b = points - np.outer(height, n)
        if np.linalg.norm(a - b) <= occ.TOL:
            return None
        return occ.line(a, b)
    data = occ.BRep_Tool.Curve_s(edge, 0.0, 0.0)
    projected = GeomProjLib.ProjectOnPlane_s(data, Geom_Plane(plane), plane.Axis().Direction(), True)
    mapped = BRepBuilderAPI_MakeEdge(projected, curve.FirstParameter(), curve.LastParameter()).Edge()
    return occ.cast(mapped.Oriented(edge.Orientation()), "Edge")


def _clip(edge, face):
    result = occ.boolean("intersect", edge, [face], simplify=False).Shape()
    parts = [occ.cast(e.Oriented(edge.Orientation()), "Edge") for e in occ.parts(result, "Edge")]
    parts.sort(key=lambda e: BRepAdaptor_Curve(e).FirstParameter(), reverse=edge.Orientation() == TopAbs_REVERSED)
    return parts


def _first_vertex(source, face):
    """Identify the start of the reversed contour where the pick order is known.

    The starting edge of a parallel sketch with more than ten sides can
    depend on tiny differences in distances. A cyclic offset changes pick
    IDs, but has no effect on the region enclosed by the curve.
    """
    points = np.array([endpoints(e)[0] for e in source.edges])
    surface = BRepAdaptor_Surface(face)
    if surface.GetType() == GeomAbs_Plane:
        distances = abs((points - centre(face)) @ normal(face))
        if np.ptp(distances) <= occ.TOL:
            return (len(points) + 1) // 2 if len(points) <= 10 else None
        return int(np.argmin(distances))
    # For a triangle or quadrilateral projected radially, use the edges
    # nearest to the cylinder. Two interior crossings lead with the latter.
    if len(points) > 4 or any(BRepAdaptor_Curve(e).GetType() != GeomAbs_Line for e in source.edges):
        return None
    cylinder = surface.Cylinder()
    axis = np.array(cylinder.Axis().Direction().Coord())
    offset = points - np.array(cylinder.Location().Coord())
    positions = offset - np.outer(offset @ axis, axis)
    runs = np.roll(positions, -1, axis=0) - positions
    lengths = np.sum(runs**2, axis=1)
    abscissa = np.clip(-np.sum(positions * runs, axis=1) / np.maximum(lengths, occ.TOL**2), 0, 1)
    distances = np.linalg.norm(positions + abscissa[:, None] * runs, axis=1) - cylinder.Radius()
    if min(distances) < -occ.TOL:
        return None
    closest = np.flatnonzero(distances < min(distances) + occ.TOL)
    parallel = closest[lengths[closest] < occ.TOL**2]
    if len(parallel) == 1:
        return int(parallel[0])
    if len(closest) <= 2 and all(0 < t < 1 for t in abscissa[closest]):
        return int(closest[-1])
    if len(closest) == 2:
        common = [i for i in closest if (i - 1) % len(points) in closest]
        if common:
            return int(common[0])
    return None


def _projection(source, face):
    surface = BRepAdaptor_Surface(face)
    kind = surface.GetType()
    edges = []
    mid_parameters = {}
    for edge in source.edges:
        if kind == GeomAbs_Plane:
            projected = _flat(edge, surface.Plane())
        elif kind == GeomAbs_Cylinder:
            projected = wrapping.radial_projection(edge, face)
        else:
            raise ValueError("CST Projection requires a planar or cylindrical face. Import the final STEP assembly.")
        if projected is None:
            continue
        pieces = None
        if kind == GeomAbs_Cylinder and surface.LastUParameter() - surface.FirstUParameter() >= 2 * math.pi - 1.0e-9:
            # Do not introduce an artificial vertex at the surface's parameter seam.
            limits = occ.bounds(projected)
            target = occ.bounds(face)
            if np.all(limits[0] >= target[0] - 2 * occ.TOL) and np.all(limits[1] <= target[1] + 2 * occ.TOL):
                pieces = [projected]
        if pieces is None:
            pieces = _clip(projected, face)
        if len(pieces) == 1 and BRepAdaptor_Curve(edge).GetType() != GeomAbs_Line:
            original = BRepAdaptor_Curve(edge)
            lo, hi = original.FirstParameter(), original.LastParameter()
            a, b = BRepAdaptor_Curve(projected), BRepAdaptor_Curve(pieces[0])
            if abs(a.FirstParameter() - b.FirstParameter()) + abs(a.LastParameter() - b.LastParameter()) < occ.TOL:
                mid_parameters[len(edges)] = (half_length_parameter(original) - lo) / (hi - lo)
        edges.extend(pieces)
    if not edges:
        return None
    ambiguous = False
    if len(edges) > 1 and np.linalg.norm(endpoints(edges[0])[0] - endpoints(edges[-1])[1]) < occ.TOL:
        start = _first_vertex(source, face) if len(source.edges) == len(edges) else None
        ambiguous = start is None
        start = start or 0
        order = [(start - i - 1) % len(edges) for i in range(len(edges))]
        edges = _reverse(edges[start:] + edges[:start])
        mid_parameters = {j: mid_parameters[i] for j, i in enumerate(order) if i in mid_parameters}
    return Curve(edges, edited=ambiguous, source="projection", mid_parameters=mid_parameters)


def _project(item, body):
    tool = occ.compound(item.edges)
    faces = []
    for face in occ.parts(body.shape, "Face"):
        d = BRepExtrema_DistShapeShape(tool, face)
        if d.IsDone():
            faces.append((d.Value(), face))
    for _, face in sorted(faces, key=lambda f: f[0]):
        result = _projection(item, face)
        if result is not None:
            return result
    raise ValueError("CST curve does not project onto the target")


def _imprint_rim(body, result, tools):
    """Embed a single loop or line. The first new vertex terminates the first new edge."""
    if len(tools) > 10 or not all(BRepAdaptor_Curve(e).GetType() == GeomAbs_Line for e in tools):
        return
    points = np.array([endpoints(e) for e in tools])
    if np.any(np.linalg.norm(points[1:, 0] - points[:-1, 1], axis=1) > occ.TOL):
        return
    closed = np.linalg.norm(points[0, 0] - points[-1, 1]) < occ.TOL
    if not closed and len(tools) > 1:
        return
    ordered = points[[0, *range(len(points) - 1, 0, -1)]]
    vertices = ordered[:, 1] if closed else points[0, ::-1]
    for kind, name, locations in (("Edge", "edges", ordered.mean(axis=1)), ("Vertex", "vertices", vertices)):
        old = getattr(body, name)
        if not old or max(old) != len(old):
            continue
        new = _at_centres(result.shape, kind, locations)
        target = getattr(result, name)
        if len(new) == len(locations) and not any(i.IsSame(j) for i in new.values() for j in target.values()):
            target.update({max(old) + i: item for i, item in new.items()})


def _right_side(face, edge, pieces):
    """Locate the patch on the right of a directed cut, looking from outside the solid."""
    curve = BRepAdaptor_Curve(edge)
    if curve.GetType() != GeomAbs_Line:
        # A closed analytic conic has an interior face and an exterior annulus.
        if curve.IsClosed():
            sides = list(occ.parts(occ.BRepTools.OuterWire_s(face), "Edge"))
            contacts = [any(e.IsSame(side) for e in occ.parts(f, "Edge") for side in sides) for f in pieces]
            if sum(contacts) == 1:
                return contacts.index(False)
        return None
    a, b = endpoints(edge)
    right = np.cross(b - a, normal(face))
    for fraction in (1.0e-4, 1.0e-6, 1.0e-8):
        probe = (a + b) / 2 + fraction * right
        inside = [distance(f, probe) < occ.TOL for f in pieces]
        if sum(inside) == 1:
            return inside.index(True)
    return None


def _imprint(body, tools):
    """Follow the directed sketch when assigning the new and retained face IDs."""
    builder = occ.boolean("split", body.shape, tools, simplify=False)
    result = body.modified(builder)
    if not body.faces:
        return result
    present = {hash(f): f for f in occ.parts(result.shape, "Face")}
    if len(present) != len(body.faces) + 1:
        return result
    for index, face in body.faces.items():
        pieces = [present[hash(f)] for f in builder.Modified(face) if hash(f) in present]
        if len(pieces) != 2 or BRepAdaptor_Surface(face).GetType() != GeomAbs_Plane:
            continue
        side = _right_side(face, tools[0], pieces)
        if side is not None:
            new = max(body.faces) + 1
            result.faces[index], result.faces[new] = pieces[1 - side], pieces[side]
            if index in body.align_u:
                result.align_u[index] = result.align_u[new] = body.align_u[index]
            _imprint_rim(body, result, tools)
    return result


def project_curves(model, p):
    wrap = "wrap" in p.fields
    if not wrap and "project" not in p.fields:
        raise ValueError("CST Projection needs a Project command")
    names = [arg for method, args in p.calls if method in ("name", "addname") for arg in args]
    if not names or len(set(names)) != len(names):
        raise ValueError("CST curve projection requires distinct curve item names")
    embed = p.flag("embedintarget")
    delete = p.flag("deletecurve")
    if delete and not embed:
        raise ValueError("CST DeleteCurve requires EmbedInTarget")
    if wrap:
        target, face = bending.target_face(model, p)
    else:
        target = model.history.key(p.text("targetsolid"))
    body = model.body(target)
    items = model.curves.items
    tools = []
    for name in names:
        source = _as_item(items[name])
        mapped = bending.wrap_curve(model, p, face, source) if wrap else _project(source, body)
        if embed:
            tools.extend(mapped.edges)
        else:
            items[name] = mapped
    if embed:
        model.update(target, _imprint(body, tools))
        if delete:
            for name in names:
                del items[name]
