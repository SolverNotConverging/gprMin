"""Construct exact CAD sheets and solids for 3D DGTD.

Lengths in this API are metres, angles are degrees. The optional OpenCASCADE
binding is loaded on first construction. Geometry is immutable and can be
reused across domains without keeping a file or a CAD session alive.
"""

import zlib
from base64 import b64decode, b64encode
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .sketch import Sketch as _Sketch
from .wcs import WCS as _WCS
from .wcs import coordinates


def decode_shape(brep):
    from . import occ

    return occ.load(zlib.decompress(b64decode(brep)))


@dataclass(frozen=True)
class CADGeometry:
    """A placed sheet or solid, including disjoint pieces with the same material.

    Construct with the factories below or from an OpenCASCADE shape. Add to
    a bounded 3D DGTD domain or subgrid. Sheets require a wall material.
    The portable BRep is kept in millimetres until the final mesh conversion.
    """

    WCS = _WCS
    Sketch = _Sketch

    dimension: int
    bounds: tuple
    centroid: tuple
    area: float
    volume: float
    brep: str = field(repr=False)
    material_id: str | None = None
    material_ids: tuple | None = None
    sheet_area: float = 0.0

    @classmethod
    def from_shape(cls, shape, *, material_id=None, material_ids=None):
        """Take a copy of an OCP TopoDS shape expressed in millimetres."""
        from . import occ

        occ.check(shape, "CAD construction")
        dim = occ.dimension(shape)
        mass, centre = occ.properties(shape, dim)
        if mass <= 0 or not np.isfinite(mass):
            raise ValueError("CAD geometry must have positive finite measure")
        area = mass if dim == 2 else occ.properties(shape, 2)[0]
        sheets = list(occ.free_faces(shape)) if dim == 3 else []
        sheet_area = occ.properties(occ.compound(sheets), 2)[0] if sheets else 0
        return cls(
            dim,
            tuple(map(tuple, occ.bounds(shape) / 1000)),
            tuple(centre / 1000),
            area * 1e-6,
            mass * 1e-9 if dim == 3 else 0.0,
            b64encode(zlib.compress(occ.dump(shape))).decode("ascii"),
            material_id,
            tuple(material_ids) if material_ids is not None else None,
            (sheet_area if dim == 3 else area) * 1e-6,
        )

    @property
    def hybrid(self):
        """True for a single named object with both volume and sheet portions."""
        return self.dimension == 3 and self.sheet_area > 0

    def parts(self):
        """Yield homogeneous pieces for assigning volume and sheet mesh groups."""
        if not self.hybrid:
            yield self
            return
        from . import occ

        for part in occ.components(self.shape()):
            yield CADGeometry.from_shape(part, material_id=self.material_id, material_ids=self.material_ids)

    def shape(self):
        """Return a new OCP boundary representation in millimetres."""
        return decode_shape(self.brep)

    def tessellate(self, deflection=None, angle=0.14):
        """Return oriented triangles for display, with an optional chord error in metres."""
        from .query import tessellate

        return tessellate(self.shape(), deflection, angle)

    def contains(self, points, *, surface=False, tolerance=1e-10):
        """Classify an array of xyz points in metres against this body or its boundary."""
        from .query import contains

        if self.hybrid:
            return np.logical_or.reduce(
                [part.contains(points, surface=surface, tolerance=tolerance) for part in self.parts()]
            )
        return contains(self.shape(), points, surface=surface, tolerance=tolerance)

    def face_at(self, point, *, wcs=None, tolerance=1e-10):
        """Select one face as a sheet by a point in global or working coordinates."""
        from .query import face_at

        position = point if wcs is None else wcs.point(point)
        return self._derived(face_at(self.shape(), position, tolerance), None, None)

    def workplane(self, *, u=None):
        """Centre a right-handed working frame on a single planar face."""
        from . import occ

        faces = list(occ.parts(self.shape(), "Face"))
        if len(faces) != 1 or self.dimension != 2:
            raise ValueError("Select one planar face with face_at() before creating a workplane")
        return self.WCS(self.centroid, normal=occ.plane_normal(faces[0]), u=u)

    def assigned(self, *, material_id=None, material_ids=None):
        """Assign a scalar material or global Cartesian diagonal material IDs."""
        return replace(
            self, material_id=material_id, material_ids=tuple(material_ids) if material_ids is not None else None
        )

    @property
    def kwargs(self):
        record = dict(brep=self.brep, dimension=self.dimension)
        if self.material_id is not None:
            record["material_id"] = self.material_id
        if self.material_ids is not None:
            record["material_ids"] = self.material_ids
        return record

    @classmethod
    def box(cls, p1, p2, *, wcs=None, material_id=None, material_ids=None):
        """Construct a rectangular solid between opposite corners."""
        from . import occ

        lo, hi = np.sort([occ.xyz(p1), occ.xyz(p2)], axis=0) * 1000
        shape = occ.box(lo, hi)
        if wcs is not None:
            shape = occ.transform(shape, wcs.basis, np.asarray(wcs.origin) * 1000)
        return cls.from_shape(shape, material_id=material_id, material_ids=material_ids)

    @classmethod
    def cylinder(cls, p1, p2, radius, *, inner_radius=0, wcs=None, material_id=None, material_ids=None):
        """Construct a cylinder or tube between cap centres."""
        from . import occ

        if wcs is not None:
            p1, p2 = wcs.point(p1), wcs.point(p2)
        start, end = occ.xyz(p1), occ.xyz(p2)
        if inner_radius:
            from .profiles import disk

            frame = _WCS(start, normal=end - start)
            profile = disk(start * 1000, frame.u, frame.v, radius * 1000, inner_radius * 1000)
            shape = occ.extrude(profile, (end - start) * 1000)
        else:
            shape = occ.cylinder(start * 1000, end * 1000, radius * 1000)
        return cls.from_shape(shape, material_id=material_id, material_ids=material_ids)

    @classmethod
    def disk(cls, centre, radius, *, inner_radius=0, wcs=None, material_id=None, material_ids=None):
        """Create a circular or annular sheet parallel to the working uv plane."""
        from . import occ
        from .profiles import disk

        frame = _WCS() if wcs is None else wcs
        origin = occ.xyz(frame.point(centre)) * 1000
        shape = disk(origin, frame.u, frame.v, radius * 1000, inner_radius * 1000)
        return cls.from_shape(shape, material_id=material_id, material_ids=material_ids)

    def write_step(self, path):
        """Export this shape for inspection without replacing an existing file."""
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        writer = STEPControl_Writer()
        if writer.Transfer(self.shape(), STEPControl_AsIs) != IFSelect_RetDone:
            raise ValueError("Could not transfer CAD geometry to STEP")
        if writer.Write(str(path)) != IFSelect_RetDone:
            raise OSError(f"Could not write {path}")
        return path

    @classmethod
    def polygon(cls, points, *, holes=(), wcs=None, material_id=None, material_ids=None):
        """Make a sheet from planar vertices. Pairs lie on the working uv plane."""
        from . import occ

        def loop(vertices):
            if isinstance(vertices, _Sketch):
                return vertices._wire(wcs, close=True)
            pts = coordinates(vertices, planar=True)
            if wcs is not None:
                pts = wcs.point(pts)
            return occ.polygon(pts * 1000)

        shape = occ.face(loop(points), [loop(h) for h in holes])
        return cls.from_shape(shape, material_id=material_id, material_ids=material_ids)

    def _derived(self, shape, material_id, material_ids):
        if material_id is None and material_ids is None:
            material_id, material_ids = self.material_id, self.material_ids
        return CADGeometry.from_shape(shape, material_id=material_id, material_ids=material_ids)

    def extrude(self, vector, *, wcs=None, material_id=None, material_ids=None):
        """Extrude a sheet by a displacement or a signed height along working w."""
        from . import occ

        if self.dimension != 2:
            raise ValueError("Extrusion needs a sheet")
        if np.ndim(vector) == 0:
            vector = (0, 0, vector)
        if wcs is not None:
            vector = wcs.vector(vector)
        shape = occ.extrude(self.shape(), occ.xyz(vector) * 1000)
        return self._derived(shape, material_id, material_ids)

    def thicken(self, thickness, *, side="outside", material_id=None, material_ids=None):
        """Give a sheet a positive thickness in metres along its local normals.

        Outside follows the oriented normal, inside goes against it, and
        centered puts half the thickness on each side of the sheet.
        """
        from . import occ

        shape = occ.thicken(self.shape(), 1000 * float(thickness), side)
        return self._derived(shape, material_id, material_ids)

    def revolve(self, origin, axis, angle=360, *, wcs=None, material_id=None, material_ids=None):
        """Revolve a sheet about an axis through origin by an angle in degrees."""
        from . import occ

        if self.dimension != 2:
            raise ValueError("Revolution needs a sheet")
        if wcs is not None:
            origin, axis = wcs.point(origin), wcs.vector(axis)
        shape = occ.revolve(self.shape(), occ.xyz(origin) * 1000, axis, angle)
        return self._derived(shape, material_id, material_ids)

    def sweep(self, path, *, wcs=None, material_id=None, material_ids=None):
        """Sweep a sheet along a line or a smooth path through the supplied points."""
        from . import occ
        from .profiles import spline

        if self.dimension != 2:
            raise ValueError("Sweep needs a sheet")
        if isinstance(path, _Sketch):
            wire = path._wire(wcs, close=False)
        else:
            points = (wcs.point(path) if wcs is not None else coordinates(path)) * 1000
            if points.ndim != 2 or len(points) < 2:
                raise ValueError("A sweep path needs at least two points")
            edge = occ.line(*points) if len(points) == 2 else spline(points)
            wire = occ.wire([edge])
        shape = occ.sweep(self.shape(), wire)
        return self._derived(shape, material_id, material_ids)

    @staticmethod
    def loft(profiles, *, ruled=False, material_id=None, material_ids=None):
        """Join simple, closed sheet sections in global space to form one solid."""
        from . import occ

        profiles = tuple(profiles)
        if len(profiles) < 2:
            raise ValueError("A loft needs at least two profiles")
        wires = []
        for profile in profiles:
            loops = list(occ.parts(profile.shape(), "Wire"))
            if profile.dimension != 2 or len(loops) != 1:
                raise ValueError("Loft sections must each have one closed contour")
            wires.append(loops[0])
        return profiles[0]._derived(occ.loft(wires, ruled=ruled), material_id, material_ids)

    def boolean(self, operation, other, *, material_id=None, material_ids=None):
        """Add, subtract, intersect or imprint bodies, inheriting this body's material."""
        from . import occ

        operation = operation.lower()
        if operation == "imprint":
            _, result = occ.imprint(self.shape(), other.shape())
        elif operation not in ("add", "subtract", "intersect"):
            raise ValueError("Expected add, subtract, intersect or imprint")
        elif self.hybrid or other.hybrid or self.dimension != other.dimension:
            result = occ.mixed_boolean(operation, self.shape(), other.shape())
        else:
            result = occ.boolean(operation, self.shape(), [other.shape()]).Shape()
        return self._derived(result, material_id, material_ids)

    def add(self, other):
        """Return the union with another body."""
        return self.boolean("add", other)

    def subtract(self, other):
        """Cut the other body out of this one."""
        return self.boolean("subtract", other)

    def intersect(self, other):
        """Return the region common to both bodies."""
        return self.boolean("intersect", other)

    def imprint(self, other):
        """Divide this body's boundary where it meets the other body."""
        return self.boolean("imprint", other)

    def transformed(
        self, *, matrix=None, origin=(0, 0, 0), translation=(0, 0, 0), wcs=None, material_id=None, material_ids=None
    ):
        """Apply a matrix about a pivot, then translate in the same coordinate system."""
        from . import occ

        matrix = np.eye(3) if matrix is None else np.asarray(matrix, dtype=float)
        if wcs is not None:
            axes = np.asarray(wcs.basis)
            matrix = axes @ matrix @ axes.T
            origin, translation = wcs.point(origin), wcs.vector(translation)
        centre = occ.xyz(origin) * 1000
        offset = centre - matrix @ centre + occ.xyz(translation) * 1000
        return self._derived(occ.transform(self.shape(), matrix, offset), material_id, material_ids)

    def translated(self, vector, *, wcs=None):
        """Displace a copy by a vector in metres."""
        return self.transformed(translation=vector, wcs=wcs)

    def rotated(self, axis, angle, *, origin=(0, 0, 0), wcs=None):
        """Rotate a copy by a right-handed angle in degrees about an axis through origin."""
        from . import occ

        return self.transformed(matrix=occ.rotation(axis, angle), origin=origin, wcs=wcs)

    def mirrored(self, normal, *, origin=(0, 0, 0), wcs=None):
        """Reflect a copy across the plane through origin with the given normal."""
        from . import occ

        return self.transformed(matrix=occ.reflection(normal), origin=origin, wcs=wcs)

    def scaled(self, factors, *, origin=(0, 0, 0), wcs=None):
        """Scale a copy about origin by a single factor or three working-axis factors."""
        from . import occ

        factors = np.asarray(factors, dtype=float)
        if factors.ndim == 0:
            factors = np.repeat(factors, 3)
        return self.transformed(matrix=np.diag(occ.xyz(factors)), origin=origin, wcs=wcs)
