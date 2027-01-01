# A bent-wire loop antenna

A straight PEC cylinder becomes a loop when you bend it about the z axis.
The ends of the curved wire point in slightly different directions. A box
cuts them back to parallel faces so a line feed can span the gap without
entering the conductor.

![Oblique view of the loop with the feed line in red](geometry.png)

## Run the example

Install gprMax with the CAD and DGTD extras. From a source checkout, run

```console
python -m pip install -e ".[cad,dgtd]"
python -m examples.dgtd.loop_antenna.run --geometry-only
python -m examples.dgtd.loop_antenna.run
```

The [Python script](run.py) also runs on its own after installation.
Use `--gpu 0` for the first CUDA device if you have PyCUDA and the CUDA
toolchain installed. PyVista is optional for the geometry view.

## Follow the wire to the feed

1. Set the working origin 15 mm to the left of the loop centre. The local
   *u* axis follows the straight wire along *y*. The local *v* axis runs
   parallel to *z*.
2. Bend the 2.5 mm diameter cylinder around a 15 mm centreline radius.
   The starting length leaves a little extra wire for trimming.
3. Cut the faces at *y* = ±1.5 mm. The centreline crosses both planes at
   *x* = √(15² − 1.5²) mm. These intersections give the two feed points.
   The red marker records their location. `g.TransmissionLine` supplies the
   excitation, with a 50 Ω reference and a 0.30 mm line radius.

The 3 GHz Ricker pulse excites the loop in free space. DGTD uses P2 fields
on curved quadratic tetrahedra, four levels of local time stepping and a
4 ns record. The mesh conforms to the wire surface.

## Read the result

![Loop reflection, input impedance and two cuts of directivity](result.png)

On this mesh the lowest sampled reflection is −6.52 dB at 3.45 GHz.
The input impedance there is 125.3 − j38.9 Ω. The loop therefore
reflects part of the incident wave even at the bottom of the dip.
At 3 GHz the directivity is 3.13 dBi along the loop axis and −10.71 dBi
along *+y*.

The 4 ns record contains 50,487 samples. Dropping the last 0.5 ns changes
the plotted reflection by less than 0.001 dB. A mesh warning for the
high-frequency tail of the pulse starts near 5 GHz, above the plotted
band. Check the mesh separately before extending the sweep.

The impedance is the Fourier-domain ratio *V/I* at the gap. The plotted
reflection uses (Z − 50 Ω)/(Z + 50 Ω). The 25 MHz spacing samples the
spectrum of one finite record. It does not give independent 25 MHz
resolution. For the radiation cuts, 0° is +z. Positive angles sweep
towards +x or +y. The polar plots stop at −24 dBi.

The script writes `runs/loop_antenna/` by default. Use `--output DIR` to
change it and `--plot-only` to reuse `loop_antenna.h5`. The saved
[reflection and impedance](reflection.csv) and [directivity cuts](cuts.csv)
are from this mesh. Refine the wire and feed region before using the
numbers for a design.

## Compare the tuned loop with COMSOL RF

Scaling the wire, bend and gap by 1.104 moves the reflection minimum
towards the centre of the 2–4.25 GHz band. The bend radius is 16.56 mm
and the gap is 3.312 mm. Both models use a 50 Ω reference and a nominal
feed radius of 0.3312 mm. DGTD uses a regularized line and a 2.6 ns record.
COMSOL drives a cylindrical current volume and averages the electric field
over it to obtain the gap voltage.

DGTD reaches −6.54 dB at 3.130 GHz. COMSOL reaches −6.33 dB at 3.125 GHz.
These are the lowest sampled reflections. The loop still has capacitive
reactance there. The samples are 5 MHz apart in DGTD and 62.5 MHz apart
in COMSOL, so the 5 MHz difference does not resolve a resonance shift.

![DGTD and COMSOL reflection for the tuned split loop](comparison.png)

From the repository root, redraw the plot from the saved
[DGTD](dgtd_tuned.csv) and [COMSOL](comsol_tuned.csv) samples.

```console
python -m examples.dgtd._shared.plot_antenna_comparison loop_antenna
```

To repeat the comparison, run the following commands from the same directory.
The COMSOL step requires MPh and a licensed COMSOL RF installation. The
reference run used COMSOL 6.4 with quadratic Nédélec elements. Choose a
new output file for each COMSOL run. Append `--gpu 0` to the DGTD command
to use CUDA.

```console
python -m examples.dgtd.loop_antenna.run --comparison
python -m examples.dgtd._shared.antenna_comsol loop_antenna runs/loop_antenna/comparison/comsol.csv
python -m examples.dgtd._shared.plot_antenna_comparison loop_antenna --dgtd runs/loop_antenna/comparison/reflection.csv --comsol runs/loop_antenna/comparison/comsol.csv
```

### Compare the tuned radiation patterns

Both solvers report total directivity in dBi at 2.5, 3.0, 3.125 and 3.5 GHz.
The xz and yz cuts run from −180° to +180° in 3° steps. Zero points along
+z. Positive angles turn towards +x in the xz plane and +y in the yz plane.
Each solver normalizes by its total radiated power. This preserves
differences in peak directivity. The plots stop at −24 dBi and the CSV
files retain the values below that floor.

![COMSOL directivity in the xz and yz planes](far_field.png)

Redraw the saved [COMSOL cuts](comsol_cuts.csv)
without running either solver.

```console
python -m examples.dgtd._shared.plot_antenna_comparison loop_antenna --far-field
```

To overlay a new DGTD run on the supplied COMSOL results, use

```console
python -m examples.dgtd.loop_antenna.run --comparison --gpu 0
python -m examples.dgtd._shared.plot_antenna_comparison loop_antenna --far-field --dgtd runs/loop_antenna/comparison/cuts.csv --output overlay.png
```

The COMSOL script evaluates `emw.normEfar` and integrates its squared
magnitude over the sphere. It checks the normalization on two angular
grids. To compare fresh results, run

```console
python -m examples.dgtd._shared.antenna_comsol loop_antenna runs/loop_antenna/comparison/comsol_cuts.csv --far-field
python -m examples.dgtd._shared.plot_antenna_comparison loop_antenna --far-field --dgtd runs/loop_antenna/comparison/cuts.csv --comsol runs/loop_antenna/comparison/comsol_cuts.csv
```
