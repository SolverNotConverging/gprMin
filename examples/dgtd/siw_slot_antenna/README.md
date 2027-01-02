# A microstrip-fed SIW slot antenna

A tapered microstrip launches a wave into a substrate-integrated
waveguide (SIW). Two rows of vias connect the top conductor to the ground
plane and act as the side walls. A third row shorts the far end. The
longitudinal slot sits off the centreline so it interrupts the transverse
surface current in the lid.

![The microstrip taper, radiating slot and conducting vias on FR-4](figures/geometry.png)

## Run the example

Install gprMax with the CAD and DGTD extras. From a source checkout, run

```console
python -m pip install -e ".[cad,dgtd]"
python -m examples.dgtd.siw_slot_antenna.run --geometry-only
python -m examples.dgtd.siw_slot_antenna.run
```

The [Python script](run.py) runs independently after
installation. Add `--gpu 0` for the first CUDA device if you have PyCUDA
and the CUDA toolchain installed. The optional PyVista renderer shows
the vias through the partially transparent board.

## Inspect the transition

| Feature | Value |
| --- | --- |
| FR-4 board | 29.5 mm × 13 mm × 1.6 mm |
| Relative permittivity | 4.3 |
| Bulk conductivity | 0.04784 S/m, equivalent to a loss tangent of 0.02 at 10 GHz |
| Microstrip | 3 mm wide for 5 mm, then a 6 mm taper to 5.6 mm |
| Via fences | 10 mm between rows, 1.2 mm diameter, 2 mm pitch |
| Slot | 9 mm × 1 mm, offset 1.8 mm from the centreline |

These FR-4 values describe one illustrative board. The conductivity is
constant, so the loss tangent varies with frequency. The metal is PEC.
The top and bottom conductors are sheets. The taper and slotted lid form
one CAD face with an inner boundary.

The waveguide port spans a 12 mm × 6 mm cross section at *x* = −17 mm.
It includes the FR-4, the strip and air above it. The matched extension
launches the fundamental microstrip mode along +x. Reflection is measured
at the input edge of the board, 5 mm before the taper. It includes the
transition, the slot and the shorted end.

## Read the result

![Modal reflection, input field and directivity cuts](figures/result.png)

At 8.20 GHz the returning wave has about 4.6% of the incident
amplitude (−26.68 dB). The directivity along *+z* is 5.28 dBi.
At 10 GHz the reflection rises to −3.41 dB while the directivity along
*+z* is still 4.93 dBi. The pattern alone tells you little about
the input match.

The reflection minimum is sensitive to the duration of the record.
On the same mesh of 62,093 tetrahedra, the default −30 dB energy
threshold stopped the run at 2.627 ns and gave −36.74 dB at 8.20 GHz.
The example uses −50 dB and records the full 4 ns. The final energy
is 55.3 dB below the peak. The minimum stays at the same sampled
frequency, but its depth changes by 10.05 dB. Extend the record
and refine the mesh before relying on the depth of this minimum.

A separate refinement check at 10 GHz split each port triangle into
four. The propagation constant changed by 0.137% and the squared field
overlap was 98.22%. Repeating the split twice reduced the change to
0.032% and raised the overlap to 99.56%. This still falls short of the
99.9% overlap criterion. Resolving the field near the strip edges
requires a finer port mesh.

The white line in the field plot marks the strip. The field plotted
in dB is relative to the largest sampled electric field at 10 GHz.
The reflection curve gives 20 log₁₀ |b₁/a₁| for the returning and incident
modal amplitudes. The lossy mode carries reactive power, so |b₁/a₁|² alone
does not give the fraction of power reflected. The impedance in the
[reflection table](results/reflection.csv) is the transverse **field** impedance.
The port has no imposed 50 Ω circuit reference.

Directivity is referenced to total radiated power. It excludes mismatch
and dielectric loss from the normalization. In both [angular cuts](results/cuts.csv)
0° is +z. Positive angles turn towards +x or +y. The plot floor is −24 dBi.

The script writes `runs/siw_slot_antenna/` by default. Use `--output DIR`
to change it. Keep `siw_slot_antenna.h5` and `microstrip.modes.h5` together
to regenerate the plots with `--plot-only`. For a design study, check the
port window, strip edges, via discretization and record length under
refinement.

## Compare the tuned SIW with COMSOL RF and CST

Scaling the antenna and port aperture by 0.82 moves the reflection dip
towards 10 GHz. The slot measures 7.38 × 0.82 mm and the board is 1.312 mm
thick. All models keep the same FR-4 conductivity and excite the fundamental
microstrip mode at the board edge. DGTD uses a matched guide. COMSOL uses
a numerical port with a PEC backing and solves the mode at each frequency.

The sampled reflection minimum is −16.85 dB at 10.08 GHz in DGTD
and −14.26 dB at 10.18 GHz in COMSOL. The DGTD minimum is 100 MHz
lower in frequency and 2.60 dB deeper. The comparison uses the original
frequency axes.

CST gives −13.49 dB at 10.17 GHz. Its frequency-domain solver retains
six modes at the port and excites only the fundamental. With two retained
modes the minimum stays at 10.17 GHz and the rms change in reflection
magnitude is 0.0048 dB over 51 direct solutions. The second mode is
evanescent. Its amplitude decays by a factor of *e* over 5.11 mm at
10.18 GHz, longer than the 4.10 mm straight section before the taper.

A separate COMSOL check used two adaptively refined meshes with 142,462
and 157,649 tetrahedra. Recomputing the port mode on each mesh gave
−14.46 and −14.47 dB at 10.18 GHz. The change in complex reflection
relative to the finer mesh stayed below 0.53% at 10.00 GHz and from
10.16 to 10.20 GHz in 10 MHz steps. This check covers six frequencies.

![DGTD, COMSOL and CST reflection for the tuned SIW slot antenna](figures/reflection.png)

From the repository root, redraw the reflection and radiation patterns
with the [plotter](plot.py) and [saved samples from all three solvers](results/comparison.npz).

```console
python -m examples.dgtd.siw_slot_antenna.plot
```

### Run DGTD and COMSOL RF

Run the following commands from the same directory.
The COMSOL step requires MPh and a licensed COMSOL RF installation. The
reference run used COMSOL 6.4 with quadratic Nédélec elements. Choose a
new output file for each COMSOL run. Append `--gpu 0` to the DGTD command
to use CUDA.

```console
python -m examples.dgtd.siw_slot_antenna.run --comparison
python -m examples.dgtd._shared.antenna_comsol siw_slot_antenna runs/siw_slot_antenna/comparison/comsol.csv
python -m examples.dgtd._shared.plot_antenna_comparison siw_slot_antenna --dgtd runs/siw_slot_antenna/comparison/reflection.csv --comsol runs/siw_slot_antenna/comparison/comsol.csv
```

To repeat the [local convergence check](results/comsol_convergence.csv), run

```console
python -m examples.dgtd._shared.antenna_comsol siw_slot_antenna runs/siw_slot_antenna/comparison/check.csv --adaptive
```

### Run CST in the frequency domain

The [CST script](run_cst.py) uses the CST Python libraries and a solver
license. Use a Python interpreter supported by the installation and give
the project a new directory. The script builds the scaled antenna, solves
the fundamental waveguide mode at the board edge and exports the results.

```console
python -m examples.dgtd.siw_slot_antenna.run_cst runs/siw_slot_antenna/cst
python -m examples.dgtd.siw_slot_antenna.plot --cst runs/siw_slot_antenna/cst
```

Keep `siw.cst` and the `siw/` folder together. The file `mesh.csv` records
complex reflection and the maximum change across S-parameters on each
adaptive mesh at 10.18 GHz. The comparison used CST Studio Suite 2024.5
with second-order tetrahedra and open PML boundaries. Two successive
changes below 0.003 ended adaptation at 73,521 tetrahedra. Use
`--modes 2` to repeat the port check. The file `modes.csv` gives each
mode's attenuation and phase constants. The reference
impedance in `reflection.csv` comes from CST's mode solver. The script
also saves the complex line impedance in `port.csv`, the efficiencies in
`efficiency.csv` and a check on the spherical mean of linear directivity
in `normalization.csv`. Add `--export-only` to regenerate the CSV files
from the closed project and the saved directivity tables.

### Radiation patterns

All three solvers report total directivity in dBi at 9, 10, 10.18 and 11 GHz.
The xz and yz cuts run from −180° to +180° in 3° steps. Zero points along
+z. Positive angles turn towards +x in the xz plane and +y in the yz plane.
Each solver uses its total radiated power, so differences in peak
directivity remain visible. The saved samples retain values below
the −24 dBi plot floor.

![DGTD, COMSOL and CST directivity in the xz and yz planes](figures/patterns.png)

At 10 GHz the rms difference between DGTD and COMSOL is 0.54 dB in the xz plane
and 0.52 dB in the yz plane. The largest difference occurs in the
9 GHz yz cut, where the rms difference reaches 2.96 dB. The calculation
counts the shared direction at −180° and +180° once.

For the same 9 GHz yz cut, the rms difference between DGTD and CST
falls from 2.33 dB with one retained port mode to 0.44 dB with six.
The six-mode result agrees with DGTD to within 0.45 dB rms on each of
the eight cuts. The reflection minima still differ by 90 MHz.

The comparison uses P2 fields and Q2 geometry. To plot a new DGTD run
against the saved COMSOL and CST samples, use

```console
python -m examples.dgtd.siw_slot_antenna.plot --dgtd runs/siw_slot_antenna/comparison
```

The COMSOL script evaluates `emw.normEfar` and integrates its squared
magnitude over the sphere. It checks the normalization on two angular
grids. To compare fresh results, run

```console
python -m examples.dgtd._shared.antenna_comsol siw_slot_antenna runs/siw_slot_antenna/comparison/comsol_cuts.csv --far-field
python -m examples.dgtd._shared.plot_antenna_comparison siw_slot_antenna --far-field --dgtd runs/siw_slot_antenna/comparison/cuts.csv --comsol runs/siw_slot_antenna/comparison/comsol_cuts.csv
```

## Double the taper length

The longer taper widens the microstrip from 2.46 to 4.592 mm over
9.84 mm. The slot and vias stay in place. The board grows to
29.11 × 10.66 mm and its input moves to *x* = −18.86 mm. There is still
4.10 mm of straight microstrip between the port and the start of the
taper. This tests a gentler transition at the same distance from the port.
Both models include the same 0.41 mm PEC block behind the aperture.
In DGTD the block faces the exterior air. The matched guide attaches to
the input plane independently of this block.

![DGTD and CST reflection with a 9.84 mm taper](figures/long_taper_reflection.png)

For the longer taper, the saved DGTD curves use P3 fields on a Q2
mesh with a 0.15 mm edge target. The sampled minimum is −12.87 dB at
10.10 GHz. It is one DGTD frequency step (20 MHz) below the CST
minimum and 0.48 dB deeper. The largest difference at a common
frequency is 1.05 dB at 10.04 GHz.

CST solved 86 frequencies directly. Mesh adaptation ran first at
10.12 GHz, then at 9 GHz, where the radiation pattern is sensitive to
the mesh. Both stages ended after two successive maximum changes in
S-parameters below 0.0015. The final mesh has 166,714 tetrahedra.
The sampled minimum moved down by 50 MHz to 10.12 GHz and reached
−12.40 dB.

![DGTD and CST directivity with a 9.84 mm taper](figures/long_taper_patterns.png)

To redraw the reflection, radiation patterns and mesh comparisons from
the supplied archive, run

```console
python -m examples.dgtd.siw_slot_antenna.plot --long-taper
```

To repeat the solves and plot the new CSV files, run

```console
python -m examples.dgtd.siw_slot_antenna.run --long-taper --very-coarse --field-order 3 --edge-size-mm 0.15
python -m examples.dgtd.siw_slot_antenna.run_cst runs/siw_slot_antenna/cst_long --long-taper
python -m examples.dgtd.siw_slot_antenna.plot --long-taper --dgtd runs/siw_slot_antenna/long_taper_very_coarse --cst runs/siw_slot_antenna/cst_long
```

The `--very-coarse` option uses the very coarse preset, limits the maximum
size to 3.28 mm and sets the interface factor to 0.25. The geometry is Q2.
Two 1 ns P1 pilots locate metal edges for local refinement. The second
pilot runs on the first adapted mesh. The next mesh uses both sets of
targets. The field solve stops after three successive energy checks at
or below −40 dB relative to the peak. This checks the record length.

### Check local resolution

The example defaults to P2 fields. The local edge target defaults to
0.15 mm with `--long-taper` and 0.45 mm with `--comparison`. The unscaled
example runs without refinement. Use `--edge-size-mm` to change the target
and `--field-order` to change the polynomial degree of the fields.
We chose 0.15 mm for the size study by dividing the original 0.45 mm
target by three. The example supplies that fixed size on both passes.
In the general DGTD API, leaving `target_size=None` selects a size
automatically. For this standalone 3D mesh, the FR-4 bulk target at
12 GHz is 4.819 mm. The interface factor of 0.25 gives 1.205 mm.
The automatic rule would use 40% of this on the first pass (0.482 mm)
and 80% of that on the second (0.386 mm), assuming the marks include
FR-4 on both passes.

![SIW taper and slot before refinement and after each pass](figures/long_taper_mesh.png)

The initial slot perimeter has 16 mesh edges. After the first and
second passes it has 88 and 92 edges. We rebuilt each mesh from the
saved targets and checked its hash against the refinement history.

![Final P2 meshes with three local size targets on the same starting mesh](figures/long_taper_edges.png)

All three P2 runs use the same very coarse preset. The work limit
is four times the initial estimate for 0.45 and 0.15 mm, and six
times for 0.10 mm. It bounds the cost of accepting a refined mesh.
Choose a separate output directory for each run. The comparisons below
start from the same 51,773 tetrahedra. Counts include the matched guide.
The rms difference uses the 80 frequencies common to CST and DGTD,
including the closely sampled region around the dip.

| Fields | Target (mm) | Final tetrahedra | Sampled minimum | RMS difference from CST (dB) | Time (min) |
| --- | ---: | ---: | --- | ---: | ---: |
| P2 | 0.45 | 56,932 | −14.20 dB at 10.06 GHz | 1.35 | 34 |
| P2 | 0.15 | 72,336 | −13.15 dB at 10.10 GHz | 0.59 | 41 |
| P2 | 0.10 | 82,764 | −13.04 dB at 10.10 GHz | 0.48 | 67 |
| P3 | 0.15 | 72,336 | −12.87 dB at 10.10 GHz | 0.36 | 161 |

Times add the mesh refinement and field loops on an NVIDIA TITAN RTX.
They exclude setup and interrupted attempts. The P2 run at 0.10 mm
and the P3 run at 0.15 mm restarted the fields from zero after reusing
their two accepted pilot records. The mesh hashes and integration
steps matched the original selections.

The 0.15 mm target gives a median slot edge length of 0.154 mm.
The mesh grows most on the first pass, from 51,773 to 71,635
tetrahedra. The second pass increases the count by 701. The P2 and P3
runs at this target have identical meshes. P2 with a 0.10 mm target
is a faster option. Its reflection magnitude differs from P3 by
0.079 dB rms over all 201 DGTD frequencies.

The largest rms difference in directivity occurs in the 9 GHz xz cut.
It is 0.49 dB for P2 at 0.10 mm and 0.66 dB for P3 at 0.15 mm.
Across the other three frequencies, each P3 cut differs from CST by
at most 0.23 dB rms. The CST pattern at 9 GHz is sensitive to
mesh adaptation. Adapting at 10.12 GHz and 9 GHz
instead of 10.18 GHz alone, with a tighter stopping tolerance, changes
this cut by 0.81 dB rms. It changes the reflection magnitude by only
0.045 dB rms across the 84 shared CST frequencies.

### Add a COMSOL run

The supplied COMSOL results cover the 4.92 mm taper. To include a new
COMSOL solve for the longer geometry, use `--long-taper` in the COMSOL
script for both the sweep and the `--far-field` run. Save the outputs
as `reflection.csv` and `cuts.csv` in a separate directory and pass it
to the plotter with `--long-taper --comsol DIR`. The script uses a
PEC-backed numerical port for both geometries.

```console
python -m examples.dgtd._shared.antenna_comsol siw_slot_antenna runs/siw_comsol_long/reflection.csv --long-taper
python -m examples.dgtd._shared.antenna_comsol siw_slot_antenna runs/siw_comsol_long/cuts.csv --long-taper --far-field
python -m examples.dgtd.siw_slot_antenna.plot --long-taper --comsol runs/siw_comsol_long
```
