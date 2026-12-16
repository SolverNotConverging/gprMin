# Stage C · Spatial interface matching in vacuum

The test profile is `interface_matching="spatial-only"`. The control is Whitney coupling
(`"none"`). Both use the original magnetic exchange law evaluated with their own
interface bound. We kept all 12 Stage B weights fixed. No fit uses these results.

**Scope.** Use this profile for a cubic Yee mesh at full global Courant with vacuum
properties in the three exterior layers (εᵣ = μᵣ = 1). A dielectric object can sit
inside the DG volume. The default Whitney path supports a homogeneous, lossless
dielectric exterior. Full Courant here means Δt = Δx/(√3 c₀).

## Single planar interface

![Reflection in vacuum for TE and TM incidence](vacuum.png)

[Vector figure](vacuum.pdf) · [Data from Stage B](vacuum_stage_b.csv)

This figure uses the dense [Stage B sweep](../dgtd_spatial/README.md). We checked
the overlapping values against Stage C. It includes the calibration cases. The
273 paired comparisons through 75° include both polarizations and three azimuths,
with normal incidence counted once per resolution. The return is 10 log₁₀ of
total reflected power relative to incident power, including cross polarization.
A positive gain is the Whitney level minus the matched level in dB.

| Local cells per wavelength | Lower reflection | Median gain | Minimum gain |
|---|---:|---:|---:|
| 10 | 91/91 | 11.22 dB | 0.31 dB |
| 8 | 91/91 | 12.86 dB | 0.24 dB |
| 6 | 91/91 | 8.16 dB | 0.10 dB |

This result describes an isolated numerical interface in the same medium on
both sides. It does not establish a uniform gain for a finite scatterer or the
accuracy of the transmitted wave. Stage B found greater principal-wave
transmission in 266 of these 273 comparisons.

## Long-time behavior

![Signed drift in the modified leapfrog energy](cavities.png)

[Cavity metrics](cavities.csv) · [Vector figure](cavities.pdf)

Each P2 run used 500,000 full Yee steps in double precision on CUDA.
Within each pair, the mesh, host step and DG clock were identical. The
loaded cavity contains a dielectric inclusion with εᵣ = 4 inside a vacuum
interface. These tests used 100 and 168 tetrahedra, respectively.

| Cavity | DG steps per Yee step | Whitney maximum drift | Matched maximum drift | Matched late / early field energy |
|---|---:|---:|---:|---:|
| Vacuum | 30 | 1.55 × 10⁻¹⁵ | 9.55 × 10⁻¹⁵ | 1.000136 |
| Loaded | 28 | 1.44 × 10⁻¹⁵ | 9.21 × 10⁻¹⁵ | 0.999985 |

Drift is measured after 2 ns relative to the median modified energy
over 2–6 ns. The field-energy ratio compares the last 4 ns with the same
early window. All four runs passed the energy, probe and synchronized
weighted-flux checks. This is evidence for these cavities only. It does
not prove unconditional stability or preservation of ordinary magnetic flux.

After enforcing the vacuum exterior, we repeated the first 1,600 steps of
the loaded case on CPU. Both probes and all three electric components
agreed with the pre-restriction CUDA record to a joint relative L2
difference of 5.94 × 10⁻¹⁵. [Replay metrics](loaded_replay.json)

## Magnetic flux and refinement

![Exterior E and magnetic flux residuals](refinement.png)

[Refinement data](refinement.csv) · [Constant-flux check](normal_flux.csv) · [Vector figure](refinement.pdf)

We held the 84 mm vacuum cavity, 6 mm DG cube, initial field and 14 exterior
observation points fixed. Each of the four grids used 100 common sampling times.
The P2 mesh has six tetrahedra per host cell. A discrete sine series reproduced
all four uniform-Yee controls to better than 3 × 10⁻¹¹ in relative L2 norm.
The continuum control uses a separate sine expansion of the same smooth pulse.

The matched field was closer to the corresponding uniform Yee field on every
mesh. At 0.75 mm spacing the exterior electric-field difference was 0.0486%
with matching and 0.1434% with Whitney. The continuum comparison gave
3.494%, 3.443% and 3.522% for matching, Whitney and uniform Yee. A smaller
interface perturbation did not produce the smallest continuum error here.

For each region, the magnetic diagnostic is the root sum of squared signed
differences of H across each cell divided by the root sum of the squared field
magnitudes (mean of the two squared face values per component). Both sums
include time. We took fast magnetic values at their synchronized integer time
and centered the staggered slow faces before differencing them.

* In cells immediately touching a face, the ordinary flux residual increased
  from 21.86% to 23.29% as the host spacing fell from 3 to 0.75 mm.
* Across the entire exterior the same dimensionless residual fell from
  0.808% to 0.462%. Dividing by the spacing to recover a normalized divergence
  in inverse metres gives 2.69 to 6.15 m⁻¹. This rules out inferring strong
  divergence convergence from the dimensionless decrease.
* The conserved flux uses the magnetic mass divided by the exterior fraction.
  Its residual stayed below 1.14 × 10⁻¹⁴ for every region and refinement.
  On all six faces at all four resolutions, a unit weighted normal flux gives
  ordinary H samples of 0.77245, 1.19631, 0.91747 and 1.00000. The first raw
  difference is 0.42386 for this example. The half-cell sum constraint cancels
  the integrated offset while allowing the local variation. This is a test of
  the stored coefficients, separate from the time-domain residual.

## PEC sphere clearance

![Angular error at three gaps and three illuminations](clearance.png)

[All paired comparisons](clearance.csv) · [Vector figure](clearance.pdf)

We varied the closest distance between a 16 mm radius PEC sphere and
the DG boundary on a 5 mm host. Each gap used axial incidence at ψ = 90°,
face-diagonal incidence at ψ = 90° and body-diagonal incidence at ψ = 0°.
All nine comparisons per gap use 10, 8 or 6 cells per wavelength.
The 39 runs include three uniform references and 18 paired sphere and
empty-control runs per method.

| Gap | PEC tetrahedra | Fine steps | Lower angular error | Whitney RMS | Matched RMS | Lower empty scattering |
|---|---:|---:|---:|---:|---:|---:|
| 4 mm | 1,635 | 68 | 7/9 | 12.89% | 11.49% | 9/9 |
| 9 mm | 2,494 | 60 | 7/9 | 18.91% | 12.38% | 9/9 |
| 14 mm | 3,103 | 56 | 8/9 | 59.99% | 27.05% | 9/9 |

The sphere error fell in 22 of 27 comparisons, including 8/9 at ten cells
per wavelength, 8/9 at eight and 6/9 at six. The face-diagonal result
at six cells per wavelength worsened at 4 and 9 mm. The body-diagonal
result worsened at six cells per wavelength for 4 mm and eight cells per
wavelength for 9 mm. At 14 mm the axial result at ten cells per wavelength
rose slightly, from 16.62% to 16.68%.

One axial six-cell case dominates the 14 mm RMS. Its error fell from
174.84% to 74.44%, leaving a large absolute error. The incident power at
that frequency was 66.8% of the strongest sampled bin. The forward
cross section was 3.73 and 2.11 times the Mie value, respectively.
The median error across the nine cases at 14 mm went from 16.02% to
10.82%. The gap, tetrahedral connectivity and DG clock vary
together. These data support comparisons within a pair and do not
isolate the causal effect of distance.

### Refined PEC sphere meshes

The [pilot-refined sphere study](refined.csv) used three frozen mesh pairs at
9 mm clearance. Each illumination used its own archived refinement, shared
by the two methods. The RMS of the nine relative angular errors fell from
19.20% to 13.05%. Eight cases improved. For face-diagonal incidence at
ψ = 90° and six cells per wavelength, the error increased from 12.44% to
14.15%. All nine empty-control cross sections decreased.

For each sphere case the error is the L2 norm of the difference in linear
bistatic cross section from the Mie solution, divided by the L2 norm of
that solution across both principal cuts together. An empty control keeps
the sphere surface in the mesh and fills it with vacuum. We integrated its
cross section over solid angle and divided by 4π. We re-read the HDF5 data,
verified every power mask and field, and checked the frozen mesh, time step
and incident normalization in each pair. The three frequencies from one
simulation share a single incident pulse.

## Supplementary material checks

[TE and TM at 10 cells per local wavelength](reflection_10cpw.png) ·
[Vector figure](reflection_10cpw.pdf) · [All samples](materials.csv) ·
[Summary](material_summary.csv)

We varied the common, lossless, nonmagnetic medium at the same full global step.
In local cell transit units, T = c₀ Δt/(Δx √εᵣ) takes the values 0.57735,
0.28868 and 0.19245. The P3, four-fine-cubes-per-host-edge test therefore
uses 120, 60 and 40 fine steps per Yee step. We kept 10, 8 and 6 cells per
**local** wavelength by varying the frequency.

| εᵣ | Lower reflection | Median gain | More principal-wave power | Change in mean principal-wave power |
|---|---:|---:|---:|---:|
| 1 | 75/75 | +10.05 dB | 68/75 | +0.296 pp |
| 4 | 38/73 | +0.04 dB | 38/73 | +0.013 pp |
| 9 | 32/73 | −0.37 dB | 32/73 | −0.051 pp |

The 117 direction, resolution and material combinations include both
polarizations and both methods. The summary counts normal incidence once.
It sets aside the four polarization cases with no propagating principal DG
mode at six cells per wavelength, 75° incidence and 0° azimuth in the two
dielectrics. The power balance residual was below 1.2 × 10⁻⁷ and the
independent strip extraction agreed with the reflection matrices to
4.3 × 10⁻¹⁴. The strip and modal calculations share radiation maps.
The `source_case` column identifies reused maps.

At 10 cells per wavelength, 55° incidence and 45° azimuth, the TM level
changed from −39.69 to −61.65 dB in vacuum and from −53.31 to −40.94 dB
at εᵣ = 4. The latter case lost just 0.009 percentage points of principal
transmission. A dB penalty near a deep reflection minimum can be large even
when the absolute power change is small. These slower media are diagnostics
for a future material-dependent fit.

### Independent transient calculation

The [finite-box comparison](material_boxes.csv) comprises 36 full solver
runs with a two-cell-wide homogeneous P3 box and two fine cubes per host
edge. Four illuminations per medium each used an all-Yee, a Whitney and a
matched run. We evaluated the three complex electric components at 54
exterior points inside the total-field region. The metric is the L2 norm of
the complex field difference from the uniform reference divided by its
field norm. All three frequency bins passed the incident-power mask in
every run. The reading includes all six interfaces, edges and corners.

| Exterior εᵣ | Lower field residual | Median reduction |
|---|---:|---:|
| 1 | 12/12 | 7.33 dB |
| 4 | 8/12 | 1.97 dB |
| 9 | 6/12 | 0.30 dB |

The dielectric diagnostics predate the vacuum restriction. The solver
for these data is the Stage B revision recorded below. A future fit could
use the dimensionless step as a parameter and validate each set of weights
against both reflected power and transmitted principal-wave flux.

## Runtime cost

[Paired measurements](timing.csv) on a 20 × 20 × 20 host used two frozen
P2 meshes, 30 DG steps per Yee step and identical initial data. Each entry
summarizes five pairs in separate processes with alternating order. A
preliminary pair for each box was discarded. The CPU run used one pinned
thread, 30 warm-up steps and 200 timed steps. The RTX 4070 Laptop GPU run
used 50 warm-up steps and 500 timed steps with device synchronization.

| Backend | Tetrahedra | Whitney ms/step | Matched ms/step | Median paired change | Paired range |
|---|---:|---:|---:|---:|---:|
| CPU | 100 | 8.376 | 8.432 | +0.003% | −1.53% to +1.91% |
| CPU | 431 | 31.570 | 32.032 | +0.57% | −0.44% to +1.46% |
| CUDA | 100 | 1.038 | 1.029 | −0.01% | −2.98% to +0.47% |
| CUDA | 431 | 1.579 | 1.574 | −0.38% | −1.36% to −0.17% |

The times are medians by method. The change is the median of the five
within-pair ratios after subtracting one. The small differences on these
two boxes do not establish a speedup. The bulk material lookup added
223,344 bytes here. It scales with the host grid. The Windows GPU driver
did not expose per-process resident device memory, so those readings
remain unavailable.

## Reproduction

All measurements are local to the research branch. The raw directory is
`runs/dgtd_stage_c_20261216`. Each batch has its own manifest and output
hashes. The accuracy and long-time runs used the solver at
`678cfea0c80a807a56a8f4068253ae137961fcd4`. The CPU replay and timing
batches include the subsequent exterior-material check. The measurement
sources for the original runs are preserved in the raw `sources` directory.
The [checksums](checksums.json) identify the inputs, raw manifests and
summary files. The two focused test modules passed all 119 tests, including
the CPU and CUDA material checks.
We used double precision, Windows, OpenMP and an RTX 4070 Laptop GPU.

The following commands use a fresh output directory. Run the first group
with the Stage B solver and the Stage C measurement scripts. The dielectric
box diagnostics require that solver because the new material check rejects
such exteriors. All vacuum cases can use the current implementation.

```powershell
$r = 'runs/stage_c_repeat'
$p = 'testing.dgtd.interface_matching'
$bank = 'runs/dgtd_interface_validation/meshes'
New-Item -ItemType Directory -Path "$r/sources/gprMax/dgtd" -Force
Copy-Item gprMax/dgtd/coupling.py "$r/sources/gprMax/dgtd/"
python -m "$p.material_sweep" "$r/materials" --workers 3
python -m "$p.mesh_convergence" "$r/divergence" --levels 1 2 3 4 --duration 200
python -m "$p.flux_closure" "$r/long_stage_b" --gpu 0 --cases vacuum loaded --profiles spatial-only --steps 500000 --interval 250
python -m "$p.flux_closure" "$r/long_whitney" --gpu 0 --cases vacuum loaded --profiles none --steps 500000 --interval 250
python -m "$p.scatter_batch" "$r/clearance" --groups clearance --matching spatial-only
python -m "$p.scatter_batch" "$r/refined" --groups refine-sphere --mesh-bank $bank --matching spatial-only
python -m "$p.material_box" "$r/boxes_full" --er 4 9 1 --directions axis90 body0 body90 face90
```

Run the replay and timings with the current solver, keeping the original
source snapshot for verification. The timing commands run sequentially.

```powershell
python -m "$p.flux_closure" "$r/guard_loaded" --cases loaded --profiles spatial-only --steps 1600 --interval 20
python -m "$p.cost" "$r/cost_gpu" --steps 500 --warmup 50 --gpu 0 --boxes 2 4 --repeats 5 --matching spatial-only --mesh-bank $bank
python -m "$p.cost" "$r/cost_cpu" --steps 200 --warmup 30 --cpu 4 --boxes 2 4 --repeats 5 --matching spatial-only --mesh-bank $bank
python -m "$p.stage_c_report" $r "$r/summary"
```

Two superseded diagnostic folders are excluded. The initial pulse in
`box_pilot` failed the source bandwidth check. We reduced the Ricker peak
frequency while retaining the three requested DFT bins. The next attempt
in `boxes` passed an unsupported material keyword to the axial wave source.
That source takes its background directly from the grid. We corrected the
driver and repeated all 36 cases in `boxes_full`. The reported values use
only the complete replacement.
