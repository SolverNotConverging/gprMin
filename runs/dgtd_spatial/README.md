# Stage B · Spatial matching at full Courant

Use `SubGridDGTD(..., interface_matching="spatial-only")` to apply fixed
weights on three Yee rows around each face. The default remains Whitney
(`"none"`). The prior `"three-row"` experiment uses different weights and
reduces the exchange filter. See the [user guide](../../docs/source/DGTD_subgrid.rst)
and [mass definitions](../../docs/source/DGTD_subgrid_theory.rst).

**All results below use the production host time step.** For these vacuum
exteriors the grid is cubic and the time step is Δx/(c√3). The usual
DGTD subcycling rule, including its integer rounding, is unchanged.
The original temporal filter is evaluated using the revised shared-edge
bound. No fitted temporal multiplier or time-step-dependent spatial
adjustment is used by the new profile.

![Reflection in both polarizations and stock sphere errors at full Courant](full_courant.png)

[Vector figure](full_courant.pdf) · [Planar summary](summary.csv) ·
[All full-step records](planar.csv.gz) · [Extra directions](probe.csv)

## Calibration and planar comparisons

The [fit](fit.json) uses 28 P3/r4 directions and resolutions at six
and ten cells per wavelength, both input polarizations and azimuths
0° and 45°. The optimization never reads the responses of the other
directions in its objective. The original holdout has been inspected
in earlier studies. The 18 new direction and resolution pairs in
`spatial_probe.fresh` were chosen after freezing the coefficients.

The 12 coefficients are represented by nine parameters. Three sum
constraints preserve the Whitney column totals for M, R and B.
The C column has a fitted excess. The search starts from
`current_diagonal` in [joint.json](../dgtd_interface_matching/joint.json).
The least-squares objective combines reflected amplitude relative to
Whitney, a penalty on its largest ratios, loss of physical transmitted
power, increased power at other temporal harmonics, co-polar phase,
and regularization of the row offsets and the two slow spectral margins.
The floor of 10⁻⁶ in the reference power limits sensitivity to near-zeros.
The optimizer reached 120 function evaluations. This is a feasible
iterate with positive masses and positive slow-block margins, with
no claim of an optimal or universally stable solution.

| Full-step population | Lower reflected power | Median gain | Higher physical transmitted power |
|---|---:|---:|---:|
| P3/r4 curves through 75° | 273/273 | 10.99 dB | 266/273 |
| Original holdout | 64/64 | 10.57 dB | 60/64 |
| Fresh samples after freezing | 36/36 | 10.77 dB | 36/36 |
| Changed DG order or tetrahedral density | 48/48 | 9.81 dB | 47/48 |
| Grazing with a propagating principal wave | 54/54 | 1.14 dB | 53/54 |

Normal incidence is counted once per resolution. Gain is Whitney minus
candidate reflected power in dB, including cross-polar return. The
principal wave is measured with its Bloch flux, with both polarizations
included. The 18 below-cutoff comparisons have no propagating principal
wave and are listed separately in the CSV. The additional 45–65° sweep at
45° azimuth overlaps the original plan and is excluded from the table.

For the 273 main comparisons, the earlier joint weights with full
exchange (`fixed_a`) improve transmission in 150 cases, and the earlier
separate fit (`fixed_b`) improves it in 176. Their median reflection
gains are 16.18 and 17.58 dB. The new fit trades some of this gain for
better physical transmission. The largest transmission loss is 0.0074
percentage points on the main curves, 0.0271 on the holdout and 0.2792
on the changed-mesh or order tests. These results cover pure TE and TM.

## Three-dimensional checks

* On the stock P2 PEC sphere, the RMS angular error over 121 frequencies
  fell from 3.59% to 2.86%. Error and empty-box scattering decreased at
  every frequency. The samples are correlated bins of one 12.8 ns pulse
  per configuration. [Sphere and empty-control data](boxes.csv)
* With the seven original frequencies, the new profile improved the band
  RMS at 26/26 acquisition lengths. At 204.8 ns, Whitney gave 3.62%,
  the spatial profile 3.03% and the earlier joint profile 11.03%.
  The 12.8 ns overlap was checked against the independent dense run.
  [Errors over time](windows.csv) · [Complex fields](windows.npz)
* Across six illuminations on the coarse P2 sphere, RMS error fell
  from 18.82% to 12.27% over 18 comparisons. Two cases regressed.
  The largest increase was 1.74 percentage points for face-diagonal
  incidence at ψ = 90° and six cells per wavelength. The other was
  0.28 points on the body diagonal at ψ = 0° and eight cells per wavelength.
  Empty-box scattering decreased in all 18 comparisons.
* Seven paired closed cavities ran for 5,000 steps. The largest relative
  modified-energy drift for the new profile was 5.56 × 10⁻¹⁶ or less.
  The synchronized storage-weighted flux residual stayed below
  3.5 × 10⁻¹³. The normalized change in physical divergence reached
  0.309 in cells next to the DG faces. This remains a limitation.
  [Cavity runs](cavities.csv) · [Flux summary](flux_closure.csv) ·
  [Time samples](flux_closure.csv.gz)

Sphere error is the relative L2 norm in linear cross section over the
two 61-point cuts together. Each frequency has equal weight in the
band RMS. In `boxes.csv`, `value` is this error for `pec` and integrated
scattering cross section in square metres for `ghost`. The latter uses
the separate solid-angle quadrature. The long-record Whitney and joint
comparisons use the [previous records](../dgtd_interface_validation/stock_windows.csv)
on the same mesh, frequency grid and fine clock.

## Supplementary clock diagnostics

A prior TM near-null at 55° incidence and 45° azimuth motivated a
short-step diagnostic. At fixed angular frequency ω the discrete
Yee frequency is 2 sin(ωΔt/2)/Δt. Changing Δt shifts the discrete
admittance and the cancellation angle, and changes the alias interval
2π/Δt. Full-step weights can therefore increase the return near that
null. The solver warns at a requested host factor of 0.5 or less and
continues at the user's step. The diagnostic does not enter the fit or
the reported populations. The material-similarity regression separately
holds cΔt/Δx constant across a 9/8 change in refractive index.

## Reproduction

Use the [experiment environment](../../testing/dgtd/interface_matching/README.md)
and start at the repository root. The following commands re-evaluate
the saved radiation and flux maps and regenerate the figure.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
P=testing.dgtd.interface_matching
D=runs/dgtd_spatial
python -m "$P.spatial_fit" "$D"
python -m "$P.spatial_probe" "$D"
python -m "$P.spatial_report" "$D"
```

To refit from the archived DG radiation maps, use a fresh destination.
The probe command below recomputes its own radiation maps. The full-step
supplementary angle grid can also reuse an existing signed clock-probe
batch via `--reuse`. Validation checks the new fit against the independent
time-periodic strip before writing the measurements.

```bash
OUT=$(mktemp -d)
python -m "$P.spatial_fit" "$OUT/refit" --refit
python -m "$P.spatial_probe" "$OUT/refit" --build --workers 4
```

To repeat the box and cavity checks, select an available CUDA device.
The scripts use the frozen tetrahedral meshes for the sphere and
empty control. Use the following from the same shell.

```bash
M=runs/dgtd_interface_validation/meshes
python -m "$P.spatial_boxes" "$OUT/paired" pec --gpu 0
python -m "$P.spatial_boxes" "$OUT/paired" ghost --gpu 0
python -m "$P.window_sweep" "$OUT/late" "$M" --factor 128 --single pec spatial-only --gpu 0
python -m "$P.flux_closure" "$OUT/cavities" --gpu 0 --profiles none spatial-only
python -m "$P.spatial_report" "$D" --root "$OUT"
```

The earlier [validation package](../dgtd_interface_validation/README.md)
is frozen at revision `7a1de0ca`. Its source hashes describe that revision.
