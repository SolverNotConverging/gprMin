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
