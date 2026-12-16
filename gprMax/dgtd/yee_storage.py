"""Assemble the three-row profile once per staggered Yee degree of freedom."""

from types import SimpleNamespace

import numpy as np

from .matching import EXCHANGE_SCALE, REFERENCE, SPATIAL, clock_rows, exchange_weight


def _curl_samples(ids, shape, offset):
    """Return the four opposite-field samples read by each whole Yee curl."""
    component, *xyz = np.unravel_index(ids, (3, *shape))
    cell = np.stack(xyz)
    unit = np.eye(3, dtype=int)
    for step in (1, 2):
        axis = (component + step) % 3
        other = (component - step) % 3
        yield np.ravel_multi_index((other, *cell), (3, *shape))
        neighbor = cell + offset * unit[axis].T
        yield np.ravel_multi_index((other, *neighbor), (3, *shape))


class Storage:
    """Dimensionless exterior masses, relative to an uncut voxel.

    E edges have four incident cells and H faces have two. An exterior
    cell in a face prism contributes its fraction of the directional mass
    change. Cells outside two or more box intervals remain ordinary Yee
    cells. At a box edge, two prisms contribute to the same unknown.
    """

    def __init__(self, lo, hi, shape, magnetic, *, assembly="dual", rows=None):
        if assembly not in ("dual", "tensor", "interior"):
            raise ValueError("Unknown Yee storage assembly")
        self.assembly = assembly
        ids, fractions, entries, shares = [], [], [], []
        for axis in range(3):
            a, b = (axis + 1) % 3, (axis + 2) % 3
            for component in range(3):
                # Integer locations along a direction are incident to two
                # cells there. Half-integer locations belong to just one.
                integer = (np.arange(3) == component) == magnetic
                x, y = np.meshgrid(
                    np.arange(lo[a], hi[a] + int(integer[a])),
                    np.arange(lo[b], hi[b] + int(integer[b])),
                    indexing="ij",
                )
                x, y = x.ravel(), y.ravel()
                share = np.ones(len(x))
                for d, coord in ((a, x), (b, y)):
                    if integer[d]:
                        share[(coord == lo[d]) | (coord == hi[d])] *= 0.5
                geometric_share = share.copy()
                if assembly == "interior":
                    # Keep only centers more than one cell from every crease.
                    # Use physical positions to respect the Yee staggering.
                    for d, coord in ((a, x), (b, y)):
                        position = coord if integer[d] else coord + 0.5
                        share[(position <= lo[d] + 1) | (position >= hi[d] - 1)] = 0.0
                normal = component == axis
                column = (2 if normal else 0) + int(magnetic != normal)
                for sign, boundary in ((-1, lo[axis]), (1, hi[axis])):
                    for j in range(3):
                        xyz = np.empty((3, len(x)), int)
                        xyz[a], xyz[b] = x, y
                        xyz[axis] = boundary + sign * j - int(sign < 0 and not integer[axis])
                        ids.append(np.ravel_multi_index((component, *xyz), (3, *shape)))
                        # At the interface half the axial dual interval is
                        # inside the box. Along a shared edge only a quarter
                        # of the whole dual volume is inside.
                        half = bool(j == 0 and integer[axis])
                        fractions.append(1 - 0.5 * geometric_share if half else np.ones_like(share))
                        shares.append((0.5 if half else 1.0) * share)
                        entries.append(np.full(len(share), 4 * j + column, dtype=np.int8))
        self.ids, self._index = np.unique(np.concatenate(ids), return_inverse=True)
        self._entries = np.concatenate(entries)
        self._shares = np.concatenate(shares)
        self.fraction = np.ones(len(self.ids))
        np.minimum.at(self.fraction, self._index, np.concatenate(fractions))
        self.set_rows(REFERENCE if rows is None else rows)

    def set_rows(self, rows):
        """Use R and B as stiffnesses, with the geometric curl left intact."""
        factors = rows.copy()
        factors[0, ::2] *= 2
        factors[:, 2:] = 1 / factors[:, 2:]
        local = factors.ravel()[self._entries]
        self.mass = self.fraction.copy()
        if self.assembly == "tensor":
            np.multiply.at(self.mass, self._index, local)
        else:
            self.mass += np.bincount(
                self._index, weights=self._shares * (local - 1), minlength=len(self.ids)
            )
        if not np.isfinite(self.mass).all() or self.mass.min() <= 0:
            raise ValueError("Nonpositive or nonfinite Yee exterior mass")

    def indices(self, ids):
        index = np.searchsorted(self.ids, ids)
        if np.any(index >= len(self.ids)) or not np.array_equal(self.ids[index], ids):
            raise ValueError("A shared Yee degree of freedom has no exterior storage")
        return index

    def rate_scale(self, ids):
        i = self.indices(ids)
        return self.fraction[i] / self.mass[i]

    def host_table(self, ids, coeff, background, fast, inside):
        """Return private curl coefficients for the ordinary bulk update.

        The existing CPU and CUDA kernels both look up a single row for each
        sample. Only the curl multipliers change. An identity row leaves the
        fine-clock and interpolated slots to the DGTD runtime.
        """
        slow = np.ones(len(self.ids), bool)
        slow[self.indices(fast)] = False
        if np.any(self.fraction[slow] != 1):
            raise ValueError("A clipped Yee sample was left on the host clock")
        scale, index = np.unique(1 / self.mass[slow], return_inverse=True)
        extra = np.repeat(coeff[background : background + 1], len(scale) + 1, axis=0)
        extra[1:, 1:4] *= scale[:, None]
        extra[0] = 0
        extra[0, 0] = 1
        ids.ravel()[self.ids[slow]] = len(coeff) + 1 + index
        ids.ravel()[fast] = len(coeff)
        ids.ravel()[inside] = len(coeff)
        return np.concatenate((coeff, extra))


class YeeStorage:
    """Resolve shared and host samples from the same six-face assembly."""

    def __init__(self, link, grid, speed, *, assembly="dual"):
        self.speed_over_dx = speed / grid.dl[0]
        self.spatial_only = link.profile == "spatial-only"
        self.rows = SPATIAL if self.spatial_only else REFERENCE
        args = (link.lo, link.hi, grid.Ex.shape)
        self.e = Storage(*args, False, assembly=assembly, rows=self.rows)
        self.h = Storage(*args, True, assembly=assembly, rows=self.rows)
        # Check both the modified sites and all fields read there. The last
        # forward curl, for example, reads unmodified E on the outer plane.
        # Clipped E edges already use the truncated exterior H contour. A full
        # backward curl on those edges would incorrectly reach into the DG box.
        whole_e = self.e.ids[self.e.fraction == 1]
        self.required_e = np.unique(
            np.concatenate([self.e.ids, *_curl_samples(self.h.ids, grid.Ex.shape, 1)])
        )
        self.required_h = np.unique(
            np.concatenate([self.h.ids, *_curl_samples(whole_e, grid.Hx.shape, -1)])
        )

    def resolve(self, edge_ids, sums, host_dt, step_count):
        """Recompute the Gram row sums without rebuilding the DG lift.

        The only clock-dependent coefficients are electric masses. Their
        inverses multiply whole rows of both the curl and the DG return.
        """
        if self.spatial_only:
            # Both sets of masses already entered the shared-edge Gram matrix.
            # Apply exactly the same bound and exchange law as ordinary Whitney.
            bound = float(sums.max())
            self.n = step_count(np.sqrt(bound))
            self.iterations = 0
            return bound, exchange_weight(bound, host_dt), None
        index = self.e.indices(edge_ids)
        old = self.e.mass[index]
        numerator = old * sums
        t = host_dt * self.speed_over_dx
        for iteration in range(32):
            mass = self.e.mass[index]
            bound = float(np.max(numerator / mass))
            weight = EXCHANGE_SCALE * exchange_weight(bound, host_dt)
            n = step_count(np.sqrt(bound))
            revised = clock_rows(t, n, weight * self.speed_over_dx**2)
            if np.max(abs(self.rows - revised)) < 5e-15:
                self.iterations = iteration + 1
                self.n = n
                return bound, weight, old / mass
            self.rows = revised
            self.e.set_rows(revised)
        raise ValueError("Three-row interface mass and fine clock failed to converge")

    def bulk(self, grid, link):
        if grid.maxpoles:
            raise ValueError("Three-row matching requires a nondispersive Yee host")
        ids = grid.ID.copy()
        e = self.e.host_table(
            ids[:3], grid.updatecoeffsE, link.background_id, link.edge_ids, link.sample_e[0]
        )
        h = self.h.host_table(
            ids[3:], grid.updatecoeffsH, link.background_id, link.h_ids, link.sample_h[0]
        )
        return SimpleNamespace(ID=ids, updatecoeffsE=e, updatecoeffsH=h)

    def write(self, group):
        data = group.create_group("yee_storage")
        data.attrs["assembly"] = self.e.assembly
        data.attrs["columns"] = "C M R B"
        data.attrs["indexing"] = "component-major C order (3, nx+1, ny+1, nz+1)"
        data.create_dataset("rows", data=self.rows)
        for name, storage in (("E", self.e), ("H", self.h)):
            for label, values in (
                ("ids", storage.ids),
                ("mass", storage.mass),
                ("fraction", storage.fraction),
            ):
                data.create_dataset(name + "_" + label, data=values, compression="gzip")
