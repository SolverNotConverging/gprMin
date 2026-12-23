"""Travelling-wave measurement and launch on finite-element line apertures."""

from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

from gprMax.eigenmode_config import EigenmodeTrackingConfig

from .geometry import quadrature
from .line_modes import LineApertureFEM
from .native_ports import _band, _modal_waveform, _row, mode_indices, write_modal_results
from .plane_wave import PLANE_WAVES
from .traces2d import LineTrace, line_derivative, port_line
from .vector_modes import port_order
from .vector_port import _drive_signals, _factor_rows


def _rims(trace):
    """Recover the two physical end conditions from the actual wall edges."""
    op = trace.op
    walls = []
    tol = 1e-9 * np.ptp(trace.geometry[..., trace.transverse])
    ends = trace.geometry[(0, -1), (0, -1)]
    for end in ends:
        tags = set()
        for (k, f), tag in op.walls.items():
            edge = np.delete(op.xyz[k], f, axis=0)
            if np.min(np.linalg.norm(edge - end, axis=1)) < tol:
                tags.add(tag)
        if len(tags) != 1 or not tags <= {"pec", "pmc"}:
            raise ValueError("Line aperture endpoints must lie on unambiguous PEC or PMC walls")
        walls.append(tags.pop())
    return tuple(walls)


def _line_fem(trace, options):
    op = trace.op
    order = port_order(options.get("element_order", "auto"), trace.p)
    if options.get("mode_polarizations") is not None:
        raise ValueError("2D DGTD line modes have no 2D irrep and cannot use mode_polarizations")
    if options.get("degenerate") is not None:
        raise ValueError("A scalar line aperture has no degenerate modal groups")
    if options.get("tracking", "auto") != "auto" or options.get("verification", "fast") != "fast":
        raise ValueError("2D DGTD line ports require automatic tracking and fast verification")
    axes = [op.axes[trace.axis], op.axes[trace.transverse], op.axes[2]]

    def tensors(frequency):
        eps, mu = op.bulk.frequency_tensors(trace.cells[0], frequency)
        return eps[:, axes], mu[:, axes]

    return LineApertureFEM(
        trace.geometry[..., trace.transverse],
        tensors,
        op.mode,
        order,
        walls=_rims(trace),
        symmetry=options.get("symmetry", "auto"),
    )


def _launch_map(fem, trace, launch):
    t = trace.transverse
    x = launch.uv[..., t]
    left = launch.geometry[:, 0, t]
    right = launch.geometry[:, -1, t]
    # The launch and reference cuts may use different partitions. Select the
    # material on the interior of each edge at the two discontinuous ends.
    interior = x.copy()
    interior[:, 0] += 1e-8 * (right - left)
    interior[:, -1] -= 1e-8 * (right - left)
    owners = np.minimum(np.searchsorted(fem.edges[:, -1], interior), len(fem.edges) - 1)
    laws = trace.op.bulk.law_ids
    if np.any(laws[trace.cells[0]][owners] != laws[launch.cells[0]][:, None]):
        raise ValueError("The 2D port launch and reference material profiles differ")
    return fem.interpolation(x, owners)


def _profiles(trace, e, h):
    """Tangential electric and magnetic profiles in the DG state ordering."""
    if trace.op.tm:
        return np.concatenate([e[..., None], h[..., None] * trace.tangent], axis=-1)
    return np.concatenate([e[..., None] * trace.tangent, h[..., None]], axis=-1)


def _reciprocal_rows(trace, frame, transfer, mass, selection):
    """Project E and H separately using unconjugated reciprocal pairings."""
    e, h = frame.electric, frame.magnetic
    cross = transfer.T @ (trace.weights[..., None] * trace.basis)
    gram = np.einsum("meq,eqr,ner->mn", e, mass, h)
    if np.linalg.cond(gram) > 1e10:
        raise ValueError(
            "Ill-conditioned 2D port basis. Refine the line mesh or move the frequency"
        )
    inverse = np.linalg.inv(gram)
    # Rows map observed DG trace nodes, with fields in their native units.
    v = np.einsum("mn,neq,eqr->mer", inverse.T[selection], h, cross)
    i = np.einsum("mn,neq,eqr->mer", inverse[selection], e, cross)
    empty = np.zeros_like(v)
    return np.stack((_profiles(trace, v, empty), _profiles(trace, empty, i)), axis=1)


def _solve_band(fem, options, band, ntrack):
    frequencies = np.asarray(band.dft_frequencies)
    extra = options.get("anchors", "auto")
    if isinstance(extra, str):
        if extra != "auto":
            raise ValueError("DGTD port anchors must be auto or frequencies within the band")
        extra = []
    extra = np.atleast_1d(extra).astype(float)
    if not np.isfinite(extra).all() or np.any((extra < band.fmin) | (extra > band.fmax)):
        raise ValueError("2D port anchors must lie in the measurement band")
    config = EigenmodeTrackingConfig.from_value(options.get("tracking_config"))
    count = min(ntrack + config.extra_candidates, len(fem.free))
    if count < ntrack:
        raise ValueError("Refine the line aperture to resolve the requested mode count")
    requested = np.union1d(frequencies, extra)
    budget = (
        config.max_solves
        if options.get("tracking_config")
        else max(len(requested), config.max_solves)
    )
    solved = {}

    def solve(f, previous, depth=0):
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise ValueError("2D DGTD port exceeded tracking_config.max_solves")
        frame = fem.solve(f, count, config.residual_tolerance)
        if previous is not None:
            frame = fem.track(previous, frame)
            if frame.overlap[:ntrack].min() < config.tracking_overlap:
                if (
                    depth >= config.max_depth
                    or f - previous.frequency < f * config.min_relative_step
                ):
                    raise ValueError(f"Line mode tracking lost overlap at {f:g} Hz")
                mid = solve((previous.frequency + f) / 2, previous, depth + 1)
                return solve(f, mid, depth + 1)
        solved[f] = frame
        return frame

    previous = None
    for frequency in requested:
        previous = solve(frequency, previous)
    return solved


class LinePort:
    """One axis-normal modal feed, with the reference direction into the device."""

    mode_name = "line_FEM"
    line_impedance = np.nan

    def __init__(self, op, obj, excitation, band, waveforms, dt, steps):
        p = obj.kwargs
        self.number, self.direction = int(p["port"]), p["direction"]
        self.corners = np.asarray([p["p1"], p["p2"]], float)
        self.indices = mode_indices(p["modes"])
        self.selection = selection = np.array(self.indices) - 1
        self.launch_offset = float(p.get("launch_offset", 0))
        if not np.isfinite(self.launch_offset) or self.launch_offset < 0:
            raise ValueError("2D DGTD port launch_offset must be finite and nonnegative")
        self.pml_thickness = float(p.get("pml_backing", 0))
        self.band, self.dt = band, dt
        self.trace = trace = LineTrace(op, *port_line(obj, op.mode))
        self.normal = "xyz"[op.axes[trace.axis]]
        launch = trace if self.launch_offset == 0 else LineTrace(op, *port_line(obj, op.mode, True))
        for cut in (trace, launch):
            if op.pml_nodes[cut.cells].any():
                raise ValueError("Line port reference and launch traces must be outside the PML")
            if np.any(np.diff(op.bulk.law_ids[cut.cells], axis=0)):
                raise ValueError("Line port cuts need matching material on the two traces")
        self.fem = fem = _line_fem(trace, p)
        if launch is not trace and _rims(launch) != fem.walls:
            raise ValueError("2D launch and reference aperture rims must match")
        self.element_order, self.geometry_order = fem.order, trace.q
        self.frequencies = np.asarray(band.dft_frequencies)
        solved = _solve_band(fem, p, band, self.indices[-1])
        # In TE the signed tangent reverses with the port normal. Choose
        # consistent global electric polarity at opposite ends of a guide.
        if not op.tm and trace.tangent[trace.transverse] < 0:
            for frame in solved.values():
                frame.electric *= -1
                frame.magnetic *= -1
        self.tracking_frequencies = np.array(list(solved))
        self.frames = [solved[f] for f in self.frequencies]
        self.beta, self.impedance, self.overlap, self.power_valid = (
            np.array([getattr(frame, key)[selection] for frame in self.frames]).T
            for key in ("beta", "impedance", "overlap", "power_valid")
        )
        self.waveform, self.drive_parameters = None, None
        self.drive_signals = None
        self._forward_only = excitation is not None and self.launch_offset == 0
        if excitation is not None:
            if excitation.kwargs.get("plot_waveform"):
                raise ValueError("2D DGTD ports do not support plot_waveform=True")
            self.drive_parameters = excitation.kwargs
            self.driven_index = excitation.kwargs["mode"]
            self.waveform = _modal_waveform(excitation, band, dt, steps, waveforms, self.indices)
            self._drive(launch, solved, steps)
        # Sample just the reference edge nodes. Stream their DFT so that
        # storage does not grow with the total number of time steps.
        self.measured = np.zeros((len(self.frames), *trace.ids.shape[1:], 3), complex)
        bary, _ = quadrature(1, 2 * trace.p + 4 * trace.q + 5)
        transfer = fem.ref.basis(bary)
        self.projection = np.asarray(
            [_reciprocal_rows(trace, frame, transfer, fem.mass, selection) for frame in self.frames]
        )

    def _drive(self, launch, solved, steps):
        owners, weights = _launch_map(self.fem, self.trace, launch)
        dofs, matrix = launch.lift(sign=-1)
        rows = []
        index = self.driven_index - 1
        for frame in solved.values():
            e, h = (
                (field[index][owners] * weights).sum(-1)
                for field in (frame.electric, frame.magnetic)
            )
            values = matrix @ _profiles(launch, e, h).ravel()
            rows.append(_row(np.arange(len(dofs)), values, len(dofs)))
        basis, coeff = _factor_rows(rows)
        self.dofs = dofs
        self.drive_basis = sparse.vstack(basis).toarray()
        samples = self.waveform(np.arange(steps) * self.dt)
        self.drive_signals = np.stack(
            list(_drive_signals(samples, self.dt, self.tracking_frequencies, coeff))
        )

    def add(self, rhs, time):
        if self.drive_signals is None:
            return
        phase = time / self.dt
        i = int(np.floor(phase))
        if 0 <= i < self.drive_signals.shape[1]:
            a = self.drive_signals[:, i]
            b = self.drive_signals[:, min(i + 1, self.drive_signals.shape[1] - 1)]
            rhs.reshape(-1)[self.dofs] += (a + (phase - i) * (b - a)) @ self.drive_basis

    def sample(self, state, iteration):
        if self._forward_only:
            fields = state.reshape(-1, 3)[self.trace.ids[1]]
        else:
            fields = self.trace.sample(state)
        phase = np.exp(-2j * np.pi * self.frequencies * (iteration * self.dt))
        self.measured += (self.dt * phase)[:, None, None, None] * fields

    def spectra(self, dt, count):
        v, i = np.einsum("fmveqc,feqc->vmf", self.projection, self.measured)
        return v, i, (v + i) / 2, (v - i) / 2, np.isfinite(v) & np.isfinite(i), self.impedance

    def write_termination(self, group):
        group.attrs["Termination"] = (
            "Cartesian PML backing" if self.pml_thickness else "Domain boundary"
        )
        group.attrs["PMLThickness_m"] = self.pml_thickness

    def write_diagnostics(self, group):
        group.attrs.update(
            CrossSectionFEMOrder=self.element_order,
            CrossSectionGeometryOrder=self.geometry_order,
            CrossSectionElement=f"P{self.element_order} line",
            PowerUnits="W/m",
            Mode2D=self.trace.op.mode.mode,
        )
        diagnostic = group.create_group("modal_basis")
        for key, name in (
            ("native_beta_rad_per_m", "beta"),
            ("native_residual", "residual"),
            ("channel_residual", "residual"),
            ("individual_overlap", "overlap"),
            ("span_overlap", "overlap"),
            ("mirror_parity", "mirror_parity"),
        ):
            diagnostic[key] = np.asarray([getattr(f, name) for f in self.frames])
        for family in ("aperture", "mesh"):
            attr = "symmetry" if family == "aperture" else "mesh_symmetry"
            diagnostic[family + "_symmetry_group"] = [
                getattr(f, attr).encode() for f in self.frames
            ]
            diagnostic[family + "_symmetry_order"] = [
                int(getattr(f, attr) != "none") for f in self.frames
            ]


class Ports2D:
    """Native scalar FEM feeds and monitors on a triangular DG region."""

    def __init__(self, op, objects, waveforms, dt, steps, *, fields_only=False):
        self.dt, self.modal, self.frequencies = dt, [], ()
        ports, drives, bands = {}, {}, []
        self.requests, self.plots = [], []
        for obj in objects:
            kind = type(obj).__name__
            if kind == "EigenmodeBand":
                bands.append(obj)
            if kind == "EigenmodeFieldOutput":
                self.requests.append(obj)
            if kind in ("EigenmodePort", "EigenmodeExcitation"):
                collection = ports if kind == "EigenmodePort" else drives
                key = int(obj.kwargs["port"])
                if key <= 0 or key in collection or key != obj.kwargs["port"]:
                    raise ValueError("2D DGTD ports and drives need unique positive port numbers")
                collection[key] = obj
                if obj.kwargs.get("plot_fields"):
                    self.plots.append(key)
        if drives.keys() - ports.keys():
            raise ValueError("Unknown 2D DGTD eigenmode excitation port")
        if len({drive.kwargs.get("waveform", "auto") for drive in drives.values()}) > 1:
            raise ValueError("Simultaneous DG eigenmode excitations must use one base waveform")
        if ports and len(bands) != 1:
            raise ValueError("2D DGTD eigenmode ports require one EigenmodeBand")
        self.additional_drive = any(
            isinstance(o, PLANE_WAVES) or type(o).__name__ in ("HertzianDipole", "MagneticDipole")
            for o in objects
        )
        if ports:
            band = _band(bands[0], dt)
            self.frequencies = np.asarray(band.dft_frequencies)
            for key, obj in ports.items():
                drive = drives.get(key)
                if drive is not None and drive.kwargs["mode"] not in mode_indices(
                    obj.kwargs["modes"]
                ):
                    raise ValueError(
                        "A 2D eigenmode excitation must select a mode included at its port"
                    )
                self.modal.append(
                    LinePort(op, obj, None if fields_only else drive, band, waveforms, dt, steps)
                )

    def sample(self, state, iteration):
        for port in self.modal:
            port.sample(state, iteration)

    def add(self, rhs, time):
        for port in self.modal:
            port.add(rhs, time)

    def add_interval(self, rhs, time, step):
        for port in self.modal:
            port.add(rhs, time)

    def spectra(self, count):
        return [
            np.asarray(port.spectra(self.dt, count)[2:4]).transpose(2, 0, 1) for port in self.modal
        ]

    def write(self, h5, count):
        write_modal_results(h5, self.modal, self.dt, count, self.additional_drive)

    def export(self, prefix):
        """Export requested FEM fields and optional modal-field plots."""
        ports = {port.number: port for port in self.modal}
        prefix = Path(prefix)
        if len({o.filename for o in self.requests}) != len(self.requests):
            raise ValueError("Duplicate 2D DGTD eigenmode field output filename")
        for request in self.requests:
            selected = request.ports or sorted(ports)
            if not selected or not set(selected) <= ports.keys():
                raise ValueError("EigenmodeFieldOutput requested an unknown line port")
            with h5py.File(prefix.parent / (request.filename + ".modes.h5"), "w") as h5:
                h5.attrs.update(
                    schema="gprmax-eigenmode-fields",
                    schema_version=3,
                    discretization="line_fem",
                    coordinate_units="m",
                    normalization="1 W/m",
                )
                for key in selected:
                    _export(h5.create_group(f"ports/{key}"), ports[key])
        for key in self.plots:
            _plot(prefix, ports[key])


def _xyz(trace, values):
    xyz = np.zeros((*values.shape[:-1], 3), dtype=values.dtype)
    xyz[..., list(trace.op.axes[:2])] = values
    return xyz


def _fields(port, frame):
    """Reconstruct the longitudinal component from the scalar's mapped derivative."""
    trace, fem = port.trace, port.fem
    selection = port.selection
    e, h = frame.electric[selection], frame.magnetic[selection]
    n, t = _xyz(trace, trace.normal), _xyz(trace, trace.tangent)
    w = np.eye(3)[trace.op.axes[2]]
    tm = trace.op.tm
    scalar = e if tm else h

    dx = (fem.edges - fem.edges[:, :1]) @ line_derivative(fem.geometry, fem.ref.nodes).T
    grad = (
        trace.tangent[trace.transverse] * (scalar @ line_derivative(fem.ref, fem.ref.nodes).T) / dx
    )
    inverse = fem._coefficients(frame.frequency)[:, 1]
    normal = 1j * grad * inverse[None, :, None] / (2 * np.pi * frame.frequency)
    if tm:
        return e[..., None] * w, h[..., None] * t + normal[..., None] * n
    return e[..., None] * t - normal[..., None] * n, h[..., None] * w


def _export(group, port):
    from scipy.constants import c

    port.write_diagnostics(group)
    trace, fem = port.trace, port.fem
    group.attrs.update(
        normal_axis=trace.op.axes[trace.axis],
        transverse_axis=trace.op.axes[trace.transverse],
        direction=port.direction,
        plane_m=trace.uv[0, 0, trace.axis],
        port_id=f"port{port.number}",
        tracking="auto",
        verification="fast",
    )
    group["mode_indices"], group["frequencies"] = port.indices, port.frequencies
    group["beta_rad_per_m"] = port.beta.T
    group["neff"] = port.beta.T * c / (2 * np.pi * port.frequencies[:, None])
    group["tracking_overlap"], group["power_wave_valid"] = port.overlap.T, port.power_valid.T
    geometry = _xyz(trace, trace.geometry)
    group["geometry_nodes"], group["geometry_barycentric"] = geometry, fem.geometry.nodes
    group["barycentric"] = fem.ref.nodes
    group["sample_coordinates"] = fem.geometry.basis(fem.ref.nodes) @ geometry
    fields = np.asarray([_fields(port, frame) for frame in port.frames])
    for j, family in enumerate("EH"):
        for i, axis in enumerate("xyz"):
            group.create_dataset(
                f"fields/{family}{axis}/values",
                data=fields[:, j, ..., i],
                compression="gzip",
                shuffle=True,
            )


def _plot(prefix, port):
    from matplotlib import pyplot as plt

    trace = port.trace
    x = port.fem.edges @ port.fem.geometry.basis(port.fem.ref.nodes).T
    frame = port.frames[len(port.frames) // 2]
    e, h = _fields(port, frame)
    for i, mode in enumerate(port.indices):
        fig, panels = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
        for panel, name, field in zip(panels, ("E", "H"), (e, h)):
            for j, axis in enumerate("xyz"):
                if np.any(field[i, ..., j]):
                    panel.plot(x.ravel(), field[i, ..., j].real.ravel(), label=name + axis)
            panel.legend()
            panel.set(
                xlabel="xyz"[trace.op.axes[trace.transverse]] + " (m)",
                ylabel="V/m" if name == "E" else "A/m",
            )
        fig.suptitle(f"Port {port.number}, mode {mode}, {frame.frequency / 1e9:g} GHz")
        fig.savefig(prefix.with_name(f"{prefix.stem}_Port{port.number}_Mode{mode}.png"), dpi=150)
        plt.close(fig)
