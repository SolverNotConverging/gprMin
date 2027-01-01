Run a CST project with DGTD
===========================

If your educational CST license limits a simulation to two CPU cores,
you can keep modelling in CST and use the gprMax DGTD solver for the
calculation. With a supported NVIDIA GPU, you can accelerate the solve
using CUDA. Open the project in CST afterwards to inspect the results.

Install gprMax with Gmsh and save your self-contained 3D **HF Frequency
Domain** tetrahedral project as a ``.cst`` file. You can keep its current
name. The examples use ``model.cst`` as a placeholder for your file name
or path.

.. important::

   You still need a valid CST front-end license to create or open projects
   and view results in CST. **We do not guarantee agreement between CST
   and DGTD results.**

Command line
------------

Preview the model and DGTD settings with ``--inspect``. Omit this flag
to run the simulation.

.. code-block:: console

   python -m gprMax.toolboxes.cst model.cst --inspect
   python -m gprMax.toolboxes.cst model.cst

The second command runs on the CPU. For the first CUDA device, use
``python -m gprMax.toolboxes.cst model.cst --gpu 0`` or
``run_project("model.cst", gpu=0)`` in Python. On Windows, if CUDA
cannot find ``cl.exe``, run the command in Visual Studio Developer
PowerShell with your gprMax environment active.

Open your original project in CST to view the results. The toolbox
leaves the ``.cst`` file unchanged and places the results beside it in
a folder with the same name, without the extension. For example,
``antenna.cst`` uses ``antenna/``. The example project ``model.cst`` uses
the following two subfolders.

* ``model/Result/`` contains the files that CST reads.
* ``model/DGTD/`` contains the solver files and ``convergence.json`` for
  each transient. A multiport sweep has one subfolder per excitation.

If either folder already exists, the run stops before meshing. Use
``--output trial.cst`` or ``target="trial.cst"`` in Python to create a
separate copy with results in ``trial/``. Choose an unused name.

Ports and excitations
---------------------

Set the frequency band, port modes, excitations and monitors in CST.
Check ``excitation_plan`` in the ``--inspect`` output before a long run.

* Select **All** to compute the full S-matrix. DGTD runs one simulation
  per port and mode. Selecting a subset gives the corresponding columns.
* Select a **simultaneous excitation** for an array. DGTD drives the
  selected ports together with the saved amplitudes and phases. The
  active S-parameter of each driven channel is its outgoing wave divided
  by its incident wave. Each selected combination needs one run.
  The main project contains the independent sweep if selected, or the
  first combination otherwise. Each additional case has its own project
  under ``DGTD/``, starting with ``combination_2.cst``.

The toolbox reads each waveguide port's mode count. DGTD tracks the modes
across the band and inserts frequency anchors by midpoint refinement.
The excitation pulse also contains frequencies outside the sweep.
If it spans a modal cutoff, DGTD may solve many additional port profiles
near that frequency. These extra solves leave the requested S-parameter
frequencies unchanged.
The mode viewer starts at the solved frequency nearest the CST display
frequency. DGTD uses the saved uniform sweep if it covers the band and
otherwise samples 51 frequencies. It includes any extra far-field monitor
frequencies in the modal calculation to measure port power there.

For a lossy waveguide, the modal impedance can be complex. If a valid
outgoing-to-incident amplitude ratio lacks power-wave normalization at
any frequency, the entire trace appears under **1D Results → DGTD Modal
Coefficients**. Its squared magnitude generally differs from the power
ratio. Use the power matrix in the DGTD output for power calculations.
Power-wave traces appear under **S-Parameters** or **Active S-Parameters**.

A rectangular face port becomes a fitted current sheet with the picked
width. For a discrete line port or a lumped load, the initial radius is
one hundredth of the free-space wavelength at the upper band edge.
Contact dimensions and nearby terminals can reduce it. DGTD keeps the
radius fixed as the mesh changes. Check ``feeds`` in ``--inspect``
or ``feeds.json`` in the run directory for the dimensions in metres.

DGTD settings
-------------

DGTD reads the CST geometry, materials and boundaries. It builds its own
mesh and chooses its own time step, time limit and stopping criteria.
CST solver settings for these quantities have no effect.

.. list-table::
   :header-rows: 1
   :widths: 24 24 52

   * - Command line
     - Python
     - Default and choices
   * - ``--mesh``
     - ``mesh``
     - The default is ``coarse``. From coarsest to finest, the DGTD presets are
       ``extremely_coarse``, ``extra_coarse``, ``coarser``, ``coarse``, ``normal``,
       ``fine``, ``finer``, ``extra_fine`` and ``extremely_fine``.
       Both interfaces accept ``very_coarse`` and ``very_fine`` as aliases for
       ``extra_coarse`` and ``extra_fine``.
   * - ``--refinements``
     - ``refinements``
     - 0. Request 1 or 2 local refinement passes.
   * - ``--pml-db``
     - ``pml_db``
     - −120 dB target for reflection at normal incidence in vacuum.
   * - ``--duration-ns``
     - ``duration`` (s)
     - The longer of 20 reference pulse widths and 10 domain round trips.
   * - ``--energy-db``
     - ``energy_db``
     - −30 dB, or 0.001 of peak sampled energy.
   * - ``--dft-tolerance``
     - ``dft_tolerance``
     - Off (``None``). Set ``0.01`` to check for a maximum 1% change.
   * - ``--no-convergence``
     - ``energy_db=None``
     - Early stopping is enabled. This option runs the full time window.
   * - ``--gpu``
     - ``gpu``
     - CPU. Use ``0`` for the first CUDA device.
   * - ``--modes-only``
     - ``modes_only=True``
     - Off. Preview the waveguide modes without time stepping or refinement.

DGTD uses quadratic fields and automatic local feed sizing. With
refinement enabled, the terminal reports the decision for each pass,
the mesh size and the estimated work when a candidate mesh is available.
The same diagnostics appear in ``convergence.json``, together with
the final simulated time (``time_s``) and stopping reason (``reason``).

The outer PML is a quarter wavelength thick at the upper band edge. The
target sets its cubic conductivity profile. Actual reflection depends
on the mesh and incidence angle.

Time limit and convergence
^^^^^^^^^^^^^^^^^^^^^^^^^^

Read ``time_limit_s`` in ``--inspect`` for the maximum simulated time.
The ``automatic_limits`` section gives the two estimates in seconds.

* ``pulse_limit_s`` allows 20 widths of the reference bandpass pulse.
  One width is twice the delay to the pulse centre plus one sampling interval.
* ``domain_limit_s`` allows 10 round trips along the full domain diagonal,
  including the surrounding air and excluding the PML. The estimate uses
  the largest bulk refractive index in the model, including static Debye
  and Lorentz contributions. Symmetry cuts leave the estimate unchanged.

For a 2 to 3 GHz band the pulse limit is 74.424 ns. If one round trip
takes 1.6 ns, the pulse limit applies. If it takes 15 ns, the time limit
rises to 150 ns. An explicit duration overrides both estimates.

DGTD checks field energy every half period at the lower band edge,
rounded up to a whole number of steps. After the excitation decays,
the run stops when energy stays at least 30 dB below its sampled peak
for three consecutive checks. The progress bar shows energy and the pass
count. DGTD still computes the requested S-parameters and far fields.

Add ``--dft-tolerance 0.01`` to require and display a 1% limit on the
change in the complex spectra. For a single driven waveguide mode, the
reference amplitude for weak waves has a floor of −60 dB relative to the
incident wave at each frequency. This affects only the stopping test.

``ETA`` estimates wall time to convergence. ``window`` gives the time
remaining to the limit when an earlier stop is uncertain.

Example
-------

To use a finer mesh and one refinement pass on a separate project copy,
choose either the command line or Python.

.. code-block:: console

   python -m gprMax.toolboxes.cst model.cst --output trial.cst --mesh fine --refinements 1

.. code-block:: python

   from gprMax.toolboxes.cst import run_project

   run_project("model.cst", target="trial.cst", mesh="fine", refinements=1)

Far fields in CST
------------------

Open a monitor under **Farfields**. Change the theta and phi steps in
the plot settings to evaluate new directions from the saved complex
surface currents. CST adjusts each step to divide 180° evenly. The 5°
grid in the DGTD file does not limit the CST plot. Finer sampling changes
the plot resolution without changing the simulated fields.

For **co-polarization** and **cross-polarization**, select **Ludwig 3**
and linear polarization. Set the reference axes to match the antenna,
then select the co-polar or cross-polar component. Both components come
from the same complex vector field.

For a port-driven antenna, choose **Directivity**, **Gain** or
**Realized Gain**. Directivity normalizes the radiation pattern by
radiated power. Gain uses accepted power and therefore includes losses
in the antenna. Realized gain uses incident power and also accounts for
mismatch. Open **1D Results → Power** for the three
powers at the monitor frequencies, normalized to 1 W incident.
For an ideal voltage source, DGTD uses a 50 Ω reference. If the toolbox
warns that port power is unavailable at a frequency, use only directivity
there. Plane-wave projects report radar cross section (RCS).

Supported inputs and limits
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 17 43 40

   * - Feature
     - Supported
     - Unsupported
   * - Project
     - Saved parameters and declarative history for a 3D tetrahedral frequency-domain project
     - Time-domain or hexahedral models, live sweeps, VBA execution and 2D models
   * - Geometry
     - Bricks, straight picked Z-face extrusions, solid spheres and axis-aligned circular cylinders or tubes
     - General CAD import, Boolean operations and tapered or twisted extrusions
   * - Materials
     - Vacuum, PEC, isotropic or diagonal media, density, conductivity, Debye, Lorentz or Drude electric dispersion and impedance walls
     - Rotated tensors, magnetic dispersion, rough and coated conductors
   * - Boundaries
     - Expanded open faces with uniform clearance in vacuum and selected modal symmetry planes
     - Periodic boundaries, asymmetric background spacing and Floquet ports
   * - Excitation
     - Matched waveguide ports, discrete edge and rectangular face ports, a single voltage drive, passive RLC loads or a linear plane wave
     - Mixed modal and discrete S-matrices, time-offset combinations, current ports, arbitrary circuits and automatic de-embedding
   * - Results
     - S-parameters and supported in-band frequency monitors for electric fields, magnetic fields and far fields
     - Time monitors and monitor subvolumes

Checking imported materials
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Open ``materials.json`` in each DGTD run directory to check the properties
used in the solve. Diagonal media use the global Cartesian axes in x, y, z
order. The importer reads supported electric poles directly. For sampled
data, enter loss as a positive value in CST. Magnetic fits can use only
constant permeability and magnetic conductivity.

For fitted properties, ``electric_fit`` and ``magnetic_fit`` record the
frequency range in Hz and the largest errors over the samples used.
The importer rejects a passive fit if the relative complex error exceeds
2% or the scaled loss error exceeds 10% at any sample. The loss error is
the absolute difference in loss divided by the greater of the specified
loss and 1% of the magnitude of the complex property.
