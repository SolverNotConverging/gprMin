# A microstrip-fed SIW slot antenna

A tapered microstrip launches a wave into a substrate-integrated
waveguide (SIW). Two rows of vias connect the top conductor to the ground
plane and act as the side walls. A third row shorts the far end. The
longitudinal slot sits off the centreline so it interrupts the transverse
surface current in the lid.

![The microstrip taper, radiating slot and conducting vias on FR-4](geometry.png)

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

![Modal reflection, input field and directivity cuts](result.png)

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
[reflection table](reflection.csv) is the transverse **field** impedance.
The port has no imposed 50 Ω circuit reference.

Directivity is referenced to total radiated power. It excludes mismatch
and dielectric loss from the normalization. In both [angular cuts](cuts.csv)
0° is +z. Positive angles turn towards +x or +y. The plot floor is −24 dBi.

The script writes `runs/siw_slot_antenna/` by default. Use `--output DIR`
to change it. Keep `siw_slot_antenna.h5` and `microstrip.modes.h5` together
to regenerate the plots with `--plot-only`. For a design study, check the
port window, strip edges, via discretization and record length under
refinement.

## Compare the tuned SIW with COMSOL RF

Scaling the antenna and port aperture by 0.82 moves the reflection dip
towards 10 GHz. The slot measures 7.38 × 0.82 mm and the board is 1.312 mm
thick. Both models keep the same FR-4 conductivity and excite the fundamental
microstrip mode at the board edge. DGTD uses a matched guide. COMSOL uses
a numerical port with a PEC backing and solves the mode at each frequency.

DGTD reaches −18.86 dB at 10.00 GHz. The COMSOL sweep reaches −14.26 dB
at 10.18 GHz. The 180 MHz difference remains unexplained. The dotted line
marks the band centre. Neither curve has been shifted.

A separate COMSOL check used two adaptively refined meshes with 142,462
and 157,649 tetrahedra. Recomputing the port mode on each mesh gave
−14.46 and −14.47 dB at 10.18 GHz. The change in complex reflection
relative to the finer mesh stayed below 0.53% at 10.00 GHz and from
10.16 to 10.20 GHz in 10 MHz steps. This check covers six frequencies.

![DGTD and COMSOL reflection for the tuned SIW slot antenna](comparison.png)

From the repository root, redraw the plot from the saved
[DGTD](dgtd_tuned.csv) and [COMSOL](comsol_tuned.csv) samples.

```console
python -m examples.dgtd._shared.plot_antenna_comparison siw_slot_antenna
```

To repeat the comparison, run the following commands from the same directory.
The COMSOL step requires MPh and a licensed COMSOL RF installation. The
reference run used COMSOL 6.4 with quadratic Nédélec elements. Choose a
new output file for each COMSOL run. Append `--gpu 0` to the DGTD command
to use CUDA.

```console
python -m examples.dgtd.siw_slot_antenna.run --comparison
python -m examples.dgtd._shared.antenna_comsol siw_slot_antenna runs/siw_slot_antenna/comparison/comsol.csv
python -m examples.dgtd._shared.plot_antenna_comparison siw_slot_antenna --dgtd runs/siw_slot_antenna/comparison/reflection.csv --comsol runs/siw_slot_antenna/comparison/comsol.csv
```

To repeat the [local convergence check](comsol_convergence.csv), run

```console
python -m examples.dgtd._shared.antenna_comsol siw_slot_antenna runs/siw_slot_antenna/comparison/check.csv --adaptive
```

### Compare the tuned radiation patterns

Both solvers report total directivity in dBi at 9, 10, 10.18 and 11 GHz.
The xz and yz cuts run from −180° to +180° in 3° steps. Zero points along
+z. Positive angles turn towards +x in the xz plane and +y in the yz plane.
Each solver normalizes by its total radiated power. This preserves
differences in peak directivity. The plots stop at −24 dBi and the CSV
files retain the values below that floor.

![COMSOL directivity in the xz and yz planes](far_field.png)

Redraw the saved [COMSOL cuts](comsol_cuts.csv)
without running either solver.

```console
python -m examples.dgtd._shared.plot_antenna_comparison siw_slot_antenna --far-field
```

To overlay a new DGTD run on the supplied COMSOL results, use

```console
python -m examples.dgtd.siw_slot_antenna.run --comparison --gpu 0
python -m examples.dgtd._shared.plot_antenna_comparison siw_slot_antenna --far-field --dgtd runs/siw_slot_antenna/comparison/cuts.csv --output overlay.png
```

The COMSOL script evaluates `emw.normEfar` and integrates its squared
magnitude over the sphere. It checks the normalization on two angular
grids. To compare fresh results, run

```console
python -m examples.dgtd._shared.antenna_comsol siw_slot_antenna runs/siw_slot_antenna/comparison/comsol_cuts.csv --far-field
python -m examples.dgtd._shared.plot_antenna_comparison siw_slot_antenna --far-field --dgtd runs/siw_slot_antenna/comparison/cuts.csv --comsol runs/siw_slot_antenna/comparison/comsol_cuts.csv
```
