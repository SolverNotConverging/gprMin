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
