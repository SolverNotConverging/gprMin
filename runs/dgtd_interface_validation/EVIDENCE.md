# Measurements for the three-row Yee–DGTD interface

[Decision and main results](README.md) · [Server log](VALIDATION.md) ·
[Reproduction commands](../../testing/dgtd/interface_matching/README.md) ·
[User guide](../../docs/source/DGTD_subgrid.rst) ·
[Mass and clock definitions](../../docs/source/DGTD_subgrid_theory.rst)

The starting branch was `codex/dgtd-interface-matching` at
`b23258cc93f90d2bffd5da55ccd3a3de8de20a4b`. The original nine-stage replay
reproduced 96/96 oblique improvements with a median of 9.44 dB and all
192 clock comparisons before the solver changed. That clock study
used azimuth 0° and 6.5, 7.5 and 9.5 cells per wavelength. Those numbers belong
to the [earlier study](../dgtd_interface_matching/README.md). This study
uses its frozen `smaller_diagonal` array, whose fit reached the evaluation
limit. No coefficients were refitted.

## One interface

![TE and TM incidence curves with independently measured strip markers](reflection.png)

The [planned inputs](../dgtd_interface_matching/planned_planar_cases.csv)
cover 248 directions and clocks. Both polarizations were retained, along
with two extra stress cases. The 4,216 method and calculation records
were finite, with no invalid or near-null incident fits. The following
counts pool normal incidence once per resolution. The [full table](robustness.csv)
also gives each polarization separately. Power gain is Whitney minus
matched in dB, including the cross-polarized return. Positive values
favor matching.

| Group | Improved / valid / planned | Median gain | Smallest gain | Largest matched return |
|---|---:|---:|---:|---:|
| Full-step curves, P3/r4, 0–75° | 273 / 273 / 273 | 17.80 | 0.063 | −7.96 |
| Held-out directions | 64 / 64 / 64 | 10.41 | 0.554 | −19.95 |
| Grazing, physical DG branch propagates | 54 / 54 / 54 | 1.02 | 0.004 | −4.40 |
| Grazing, below cutoff | 5 / 18 / 18 | −0.027 | −0.158 | −0.032 |
| Shorter steps, clock rule | 32 / 36 / 36 | 6.87 | −25.66 | −12.40 |
| Changed order or mesh | 48 / 48 / 48 | 8.27 | 0.301 | −16.73 |

The full-step curves have 276/276 gains before pooling. The weakest
case, Y136 TM at 75°, goes from −8.55 to −8.62 dB. Large absolute return
persists near grazing. Below cutoff the physical transmitted plane wave
is absent, so reductions in reflected power can feed other branches.

**Y005, 45° TE at six cells per wavelength.** Whitney gives −28.11 dB,
reduced exchange alone −29.75 dB, the fixed rows alone −44.29 dB and
the two together −46.53 dB. The analytical one-row control gives
−27.77 dB. The latter shifts the drive phase to −13.21° and puts 0.711%
of incident power into folded temporal frequencies. With both changes
those figures are +1.13° and 0.252%. The factorial comparison holds the
rows fixed within each exchange pair and recomputes the cap. The
archived `current_diagonal` fit is excluded.

**Mixed polarizations.** A follow-up varies the relative amplitude
and phase of the two incident modes, using the same excitation for
both methods. Y146 at 6.4 cells per wavelength, 72° incidence and 39°
azimuth improves on both axes. With 2.32% of incident power in TE and
a −96.91° TE phase relative to TM, its return rises from −35.30 to
−34.55 dB. The independent two-period result confirms that 0.753 dB
loss within 1.21 × 10⁻¹¹ dB. This is an additional search over the
existing cases and leaves the TE and TM counts unchanged.

For P3/r4 all 170 development and held-out directions improve for
every linear polarization. Allowing elliptical polarization gives
at least one losing input in 3/138 development and 1/32 held-out
directions. Repeating the search at r = 5 and 6 gives 6 and 3 such
development directions and 3 and 2 held-out directions, respectively.
Y146 remains the worst held-out case with losses of 1.97 and 1.08 dB.
The [mixed-input test on refined meshes](polarization_mesh.csv)
uses the same incident vector in each method. Choosing independent
worst-case inputs in each method would conceal these reversals.

[Polarization dependence](polarization.pdf) ·
[Minimizing inputs](polarization.csv) · [Full admittance](admittance.csv.gz)

The [physical transmitted wave](transmission.csv.gz) is projected from
the two outgoing DG polarizations at x = 0. Its co-polar electric phase
for Y005 TE changes from −1.615° to +1.134°. Across 2,036 propagating
method records, the phase can differ from the imposed trace by as much
as 0.2053° (Y199 TM, Whitney). The 72 below-cutoff records have no such
phase. Power uses the discrete modal flux.

**Largest planned loss.** Y219 TM, six cells per wavelength, 55°
incidence, 45° azimuth and half Courant has a particularly small Whitney
return of −63.65 dB. The fixed pair gives −31.82 dB and the clock rule
−38.00 dB. The clock adjustment improves the shorter-step win count
from 27 to 32 but leaves a 25.66 dB loss here. Repeating at r = 5 and
6 still gives losses of 26.94 and 26.55 dB. Reducing the outgoing
regularizer by a decade changes the r = 4 loss by less than 0.00002 dB.

**Additional scan after seeing Y219.** With the same 45° azimuth at six
cells per wavelength, the matched TM result improves at 41/41 angles
at full Courant and only 3/41 at half Courant (45–65° by 0.5°). The
worst additional case H021 at 55.5° changes from −68.04 to −38.24 dB
with the clock rule, a 29.80 dB loss. Without the clock adjustment
the fixed pair loses 36.02 dB. This [scan](clock_probe.pdf) is separate
from the [planned comparisons](planar_pairs.csv). At 55.5° the
[independent two-period checks](clock_probe_check.csv) at the two
steps agree to within 4.27 × 10⁻¹⁴ in complex reflection over all
controls and both polarizations.

Lower reflection can coexist with lower principal-frequency transmission.
At S001 TM (7.5 cells, 57°, 42°) the gain is 7.10 dB and the change in
principal power is −0.00244 percentage points. Two order/mesh comparisons
also lose principal power, at most 0.05214 percentage points.

In 122 follow-up comparisons, reducing the outgoing regularizer from
10⁻⁸ to 10⁻⁹ changes the gain by at most 0.00020 dB and never changes
its sign. These repeats include every grazing and shorter-step direction
and seven additional directions selected after inspecting the results.
Changing to r = 5, with a newly resolved clock, reverses nine signs in
that [same subset](margins.csv). Four propagating grazing TM cases lose
up to 0.0362 dB. Four below-cutoff TE cases improve. Y211 TM at three
quarters Courant changes from a 0.622 dB gain to a 0.701 dB loss.

**All 224 P3 geometries, directions and clocks repeated.** On the
[refined meshes](mesh_summary.csv), the held-out comparisons improve
64/64 at both r = 5 and r = 6, with median gains 10.29 and 10.17 dB.
The full-step curves improve in 272/273 and 273/273 after pooling.
The exception is Y090 TM at eight cells per wavelength, 65° incidence
and 45° azimuth. Going from r = 4 through 5 to 6, its gain changes
from +1.93 to −6.12 to +1.21 dB. The matched return stays within
0.04 dB of −45.59 dB while the Whitney return passes through a deep
minimum at r = 5. There is no monotonic convergence of that gain.

[Mesh dependence](mesh.pdf) · [Paired runs](mesh_pairs.csv) ·
[All refined controls](mesh_controls.csv.gz)

An exploratory [scan near Y090](mesh_probe.pdf) varies incidence
from 60° to 70° and resolution from 7.5 to 8.5 cells per wavelength.
For r = 5, 25 of the 41 TM points favor Whitney. For r = 4 and 6
all 41 favor matching. At the center, reducing the regularizer
changes the gain by less than 0.00030 dB. The independent [two-period
checks](mesh_probe_check.csv) at r = 5 and 6 agree with the reflection
amplitudes within 1.37 × 10⁻¹³.

The result also depends on the fine step. With 150 fine steps at
r = 5, 0.574% of incident power goes to Whitney's eighth folded bin
out of 0.852% in all nonzero bins. With a shorter fine step (n = 180)
Whitney's folded total rises to 2.260% and its return rises to −40.76 dB.
The matched return changes by less than 0.003 dB. Of nine [extra
clocks](mesh_probe.csv.gz) on this mesh, three still give losses.

The periodic strip and half-space solutions share the DG load and
differ by at most 1.01 × 10⁻¹³ in complex reflection. The
[two-period calculation](double_period.csv.gz) independently reconstructs
the outgoing load with a generalized eigenvalue problem and solves for
both exchange periods. Across all 250 cases and 2,108 control and
polarization records, the largest difference in complex reflection is
1.12 × 10⁻¹¹ or less, at Y193 below cutoff. Odd harmonics stay below
4.89 × 10⁻¹⁴. The [checks](planar_checks.json) give a uniform Yee floor
of 2.05 × 10⁻¹⁴ in amplitude and a maximum power-balance residual of
1.91 × 10⁻⁷. These numerical checks on a lossless periodic model do
not estimate the error of a finite box.

The [small terminated systems](direct_check.csv) from the original
`direct.py` allow a direct test of the pulse calculation. Over eight
Whitney and revised P1/P2 configurations, every fine electric trace and
slow magnetic readout in the first eight host steps agreed with the full
matrix update within 3.67 × 10⁻¹⁵. With the same termination, the
periodic strip and modal calculation agreed in complex reflection
within 6.12 × 10⁻¹⁵.

**Causal pulse.** Starting Y005 from rest with the source 18 cells
from the interface gives −28.11 and −46.53 dB for TE over 512 steps.
The results use the five staggered E/H probe planes 4–8, extrapolated
to x = 0. The [pulse calculation](pulse.pdf) time-steps a finite
tetrahedral stack. Only the comparison uses the half-space solution.
Shorter 256-step records can put the matched TE signal within 40 dB of
the uniform continuation. They are flagged and excluded from the
long-record comparisons.

**Depth and duration controls.** At depth 2,048, with the source
18 cells from the interface and the 512-step acquisition, the [measured
TE returns](pulse.csv) are −28.11293 and −46.53203 dB. The uniform Yee
line gives −159.83 dB. For the matched pulse, principal-frequency
transmission is 99.746% and the other folded bins carry 0.252%.
All 512-step fits clear the uniform background by at least 111 dB.
The 12 flags within 40 dB of that background occur on the shorter
records.

The [depth comparison](pulse_depth.csv) detects a difference above
10⁻¹² in the unit impulse at zero-based host steps 225 and 340 for the
768- and 1,152-cube stacks relative to the 2,048-cube stack.
The largest [sampled group speed](pulse_velocities.csv) was 2.91 times
the physical wave speed. Using only the physical round trip would
have missed these returns. The early contributions were weak in the
actual pulse. Across both source positions and all four controls,
changing depth from 768 to 2,048 changes complex R by at most
4.18 × 10⁻⁹. Changing from 1,152 to 2,048 gives at most 2.61 × 10⁻¹¹.

Over [all 512-step comparisons](pulse_checks.json), the largest
discrepancy with the half-space solution is 1.20 × 10⁻⁴ in complex
R or 0.078 dB in power. Moving the probes gives changes up to
1.27 × 10⁻⁵ in R. Halving the tail of the same pulse gives changes
up to 9.23 × 10⁻⁵. The largest absolute balance error is 2.85 × 10⁻⁶.
These limits include the separate changes to exchange and storage.
Small negative bin powers down to −3.11 × 10⁻⁸ are retained as
finite-record errors.

**Causal repeat of Y219.** The TM loss at half Courant persists
in a [finite pulse from rest](Y219/pulse.pdf). At depth 3,072 with
the source 18 host cells away, the uniform continuation falls from
−82.22 dB at 768 steps to −168.74 dB at 1,536 steps. The short
Whitney measurement lies only 20.56 dB above the floor. All 30
near-null flags in [the table](Y219/pulse.csv) occur on the shorter
records. The minimum separation on the longer records is 100.13 dB.

| Y219 TM, 1,536 steps | Source at 18 cells | Source at 26 cells | Periodic model |
|---|---:|---:|---:|
| Whitney | −63.638 dB | −63.637 dB | −63.654 dB |
| Clock corrected | −37.996 dB | −37.996 dB | −37.996 dB |

The [1,024- and 3,072-cube responses](Y219/pulse_depth.csv) first
differ by more than 10⁻¹² at zero-based step 613 in the unit impulse.
Changing depth alters the fitted complex reflection by at most
7.38 × 10⁻⁹ across the measurements. For matched TM, moving the probes,
moving the source or halving the observation tail changes the
long-record coefficients by at most 6.98 × 10⁻⁸ at the larger depth.
The matched TM pulse sends 99.966% to the incident frequency and
0.0182% to folded frequencies with the nearer source.

Across all five nonuniform Y219 profiles, both depths, polarizations
and source positions, the long fits agree with the half-space solutions
within 0.023 dB in power and 1.47 × 10⁻⁴ in complex reflection. The
largest absolute long-record balance error is 1.41 × 10⁻⁶. Small
negative powers down to −4.36 × 10⁻⁹ remain in the records.

![Impulse return time and effects of source, extraction, depth and duration on complex reflection](pulse_limits.png)

[All sensitivity measurements](pulse_limits.csv) ·
[Y219 checks](Y219/pulse_checks.json) · [Fine spectra](Y219/pulse_spectra.npz) ·
[Measured mirror pairs](Y219/pulse_symmetry.csv)

**Far-end return.** The longest pulses also have a numerical estimate
of the error caused by cutting the DG chain. The calculation bounds
propagation in the interior using powers of its Fourier symbol on
two circles, accounts for reflection at both ends and propagates
the resulting impulse error through the coupled response.
The [derivation](../../testing/dgtd/interface_matching/README.md#a-bound-on-the-far-end-return)
includes the estimates between angular samples and the assumptions
used in evaluating the norms.

| Case | Depth in fine cubes | Fine ticks | Largest impulse error estimate after summing sectors | Largest port error estimate |
|---|---:|---:|---:|---:|
| Y005 | 2,048 | 61,440 | 2.40 × 10⁻⁴⁹ | 6.65 × 10⁻³⁹ |
| Y219 | 3,072 | 92,160 | 3.73 × 10⁻⁶⁷ | 3.17 × 10⁻⁵⁶ |

The 14 [independent sectors](pulse_termination.csv) cover four active
Y005 sectors and 16 Y219 sectors with symmetry. All selected a block
length of 2,048. In 56 [checks of the full state matrix](pulse_termination_audit.csv)
at grid maxima and adjoining midpoints, direct squaring and the block
recurrence agree within 4.06 × 10⁻¹² in relative norm. Every final
norm lies below its [continuous bound](pulse_termination_blocks.csv).
Propagating the port estimates through both probe fits gives upper
estimates on the change in complex reflection of 5.24 × 10⁻³⁰
over 48 Y005 fits and 9.50 × 10⁻⁴⁷ over 60 Y219 fits. The
[fit data](pulse_termination_fit.csv) include the smallest singular
values used in the normalization.
The inequalities apply in exact arithmetic. The computation uses
double-precision norms with a relative allowance of 10⁻⁵ and has no
interval certification. These very small numbers only concern the far
cut. They exclude floating-point error and finite-record effects.

[Main PDF](reflection.pdf) · [Azimuth](azimuth.pdf) ·
[Mechanisms](mechanism.pdf) · [Limits](limits.pdf) ·
[Complex anchor check](anchor.csv) · [All coefficients](planar.csv.gz) ·
[Resolution checks](convergence.csv) · [Extra angle data](clock_probe.csv.gz)

## From one face to six

The [OpenMP check](runtime_probe.csv) uses the same six tetrahedra per
fine cube as the periodic model. With the actual clock and cap, the
central magnetic readout and first one, two and three shared-edge
updates agree within 4.45 × 10⁻¹⁶ for faces four, six and eight host cells
wide, respectively. Each extra transverse cell of clearance postpones the
first edge contribution. For Y005 with Whitney, the error at fine step
five falls from 1.18 × 10⁻⁵ to 2.84 × 10⁻¹² as width increases from four
to eight. The tested full-step box gives a dimensionless squared bound of
284.96 for the matched interface, compared with 282.65 on one plane.
Using the [box caps and rows in the planar model](cap_sensitivity.csv)
changes gains by at most 0.0251 dB across 452 P3/r4 comparisons, with
no sign changes. The cap difference alone cannot explain the finite
object regressions.

**Compiled host updates.** The [harmonic check](native_periodic.csv.gz)
uses all 250 cases, TE and TM, both public profiles and all six
orientations. For each of the 6,000 checks the incoming and reflected
waves determine the initial field. Advancing the compiled Yee curls
by one step gives a maximum discrepancy of 6.33 × 10⁻¹² in E and
4.88 × 10⁻¹² in impedance-scaled H per unit incident tangential
electric amplitude. The largest occurs at Y205 TM with Whitney.
The realized dimensionless T differs from the analytical one by up
to 3.45 × 10⁻¹³. The independently solved fine period agrees with
the reconstructed boundary readout within 2.08 × 10⁻¹⁴.
The 904 overlapping records agree with the earlier P3/r4 box-cap
calculation within 7.17 × 10⁻¹⁵ in each part of the complex coefficients.

The [time-domain host check](native_strip.csv) starts from rest.
It drives the finite DG port with new fields calculated by the
ordinary 3-D Yee kernels. It uses the center-line coefficients of
each face of the two-cell box. With that box's cap, Y005 TE gives
−28.125 and −46.530 dB. For this case all 17 probe histories agree
with the reduced strip within 1.20 × 10⁻¹⁴ in field amplitude and
4.70 × 10⁻¹⁶ in complex reflection.

For Y219 the compiled update gives **−63.638 and −37.996 dB** at TM
on each of the six orientations. This reproduces a 25.64 dB loss.
The same pulse at TE goes from −31.299 to −44.898 dB. This test
uses 1,536 host steps with 60 fine steps each and a 3,072-cube stack.
The maximum difference from the reduced strip is 3.59 × 10⁻¹⁴ in
the fields and 5.74 × 10⁻¹⁶ in the complex reflection coefficients.
Both host calculations use the same finite DG port.

The [16 finite assemblies](bounds.csv) have positive weights. The maximum
squared slow step is 3.969 and the largest upper bound for the squared
fast step is 1.795, each below the Verlet limit of 4. Dual-volume
assembly changes 354 electric and 288 magnetic samples on the two-cell
box. On the four-cell box those counts rise to 1,122 and 1,008. The
strict face-interior control has no corrected samples on the smaller
box and only 90 and 144 on the larger one.

For separate six-tetrahedron test boxes, the [one-step matrices](amplification.csv)
have dimensions 2,862 (P2) and 5,598 (P3). Across both orders and all four
edge treatments, every [multiplier](multipliers.npz) differs from unit
modulus by less than 1.50 × 10⁻¹³. Relative work residuals stay below
1.46 × 10⁻¹⁵ and 64-step time reversal errors below 3.80 × 10⁻¹⁵.
These checks concern the tested discrete operators. They provide no
general stability guarantee for arbitrary meshes.

The additional [sphere operator checks](sphere_bounds.csv) reconstruct
16 lossless assemblies using the actual stock, coarse P2, coarse P3 and
pilot-refined axial meshes. Each includes the PEC sphere or the empty
control. At full Courant the maximum squared slow step is 3.99648 or
less on the 64³ grid and 3.98945 or less on the 48³ grid. The largest
fast upper bound is 1.450. The slow eigenpair residual stays below
3.69 × 10⁻¹¹ and the random DG block reconstruction error below
6.64 × 10⁻¹⁶. A stock box has 14,802 corrected electric and 14,400
corrected magnetic samples. On the coarse box these counts are
6,018 and 5,760. These tests close the outer grid with PEC and omit
the split PML terms. They check the lossless coupling only.

## Closed-cavity trajectories

![Post-source modified energy and late fields](stability.png)

All [seven pairs](cavities.csv) reached 500,000 full-Courant steps on
CUDA. The 20³ PEC host used a 3 mm cell and a 5.7775 ps step. Each
pair has the same connectivity, P2 basis and fine count. The last
columns give the largest absolute relative drift of the modified
energy after the drive, referenced to its 2–6 ns median. Samples
include step one and every 50th step. The random start has no drive.

| Case | Tetrahedra | Fine steps | Whitney | Three rows |
|---|---:|---:|---:|---:|
| Vacuum | 100 | 30 | 4.00e−15 | 6.11e−15 |
| Dielectric | 168 | 28 | 1.78e−15 | 7.22e−15 |
| PEC | 144 | 28 | 6.22e−15 | 3.11e−15 |
| Random, seed 20261215 | 100 | 30 | 4.88e−15 | 3.77e−15 |
| Graded vacuum | 402 | 222 | 8.44e−15 | 4.00e−15 |
| Four cells | 431 | 30 | 7.22e−15 | 1.77e−14 |
| Four cells, aligned | 335 | 26 | 4.66e−15 | 2.32e−14 |

The largest excursion occurred on the aligned box at step 414,050.
The median modified energy over the last 4 ns differed from the early
median by at most 1.35 × 10⁻¹⁴. The separate leapfrog field energy
had a maximum sampled ratio of 1.00232 to its own early median.
No run triggered the growth diagnostic. The [5,000 and 50,000 step
CUDA runs](duration_comparison.csv) reproduced the corresponding
receiver traces and sampled drift exactly. Across 14 uniform Verlet
[OpenMP and CUDA comparisons](backend_comparison.csv) at 5,000 steps,
the maximum relative L2 difference in the six electric channels was
9.59 × 10⁻¹⁴.

The separate LTS-Verlet experiment passed the 5,000-step invariant
check in 8 CUDA and 4 OpenMP runs with drift below 6.67 × 10⁻¹⁶.
The graded mesh used 224 fine ticks and strides 1, 2, 4 and 8 on
6, 9, 354 and 33 elements, respectively. The dielectric case used
strides 1 and 2. Vacuum and PEC used only stride 1. These are short
experimental checks. The public three-row option requires uniform Verlet.

**Accuracy at fixed energy.** A [uniform Yee reference](vacuum_reference.pdf)
uses the same drive, receiver positions, clock and 500,000-step
duration. Across both receivers and all three electric components,
the cumulative relative L2 difference over the first 2 ns rises from
1.08% to 1.72% on the small vacuum box and 3.50% to 3.96% on the large
one. The graded and aligned boxes give the same direction of change.
By 20 ns the small-box difference has grown to 9.27% and 17.33%.
In this lossless enclosure phase shifts accumulate over many passages.
The late spectra show shifts in cavity lines even with negligible
energy drift.

[Energy bands](energy_bands.csv) · [Late spectra](late_spectra.csv.gz) ·
[Uniform spectrum](yee_spectrum.csv.gz) · [Receiver errors](vacuum_reference.csv)

**Magnetic divergence.** In 14 independent 5,000-step [Yee checks](yee_flux.csv),
the change of the discrete divergence of the storage-weighted magnetic
field stays below 2.14 × 10⁻¹⁴ for matching. The ordinary physical
flux density behaves differently inside the three rows. Its normalized
divergence reaches 0.0653 in vacuum and 0.0752 in the larger aligned
box. With random initial fields the change from step 1 reaches 0.1593.
For Whitney it stays below 2.16 × 10⁻¹⁴. Outside the rows both methods
are below 1.71 × 10⁻¹⁴. This is a limitation of the modified storage.
The diagnostic uses the field norm on the same cells and one Yee spacing.
It includes only cells with all six magnetic faces on the host clock.
The [trace table](yee_flux.csv.gz) retains the absolute and normalized
changes at each sample.

**Cells sharing a DG face or edge.** A second set of 14 runs adds
all cells whose magnetic samples use both clocks. It also reconstructs
H at integer steps with the actual synchronized fast variables and a
half Faraday increment on the slow faces. The result uses the physical
field norm on the same cells as each divergence norm. For a field H
the dimensionless numerator is the norm of the sum of signed normal
face differences in each cell. For a random start take its change
from step 1. The numbers below are sampled maxima, with 94 observations
per run from step 350 through 5,000.

![Physical flux differences on the boundary and throughout the grid](flux_regions.png)

| Three rows on the vacuum box | Cells | Published half-step | Synchronized integer step |
|---|---:|---:|---:|
| Face neighbors | 24 | 0.58088 | 0.58746 |
| Edge neighbors | 24 | 0.09397 | 0.09454 |
| Six slow faces, corrected band | 144 | 0.06528 | 0.06604 |
| Outside that band | 7,800 | < 10⁻¹⁴ | < 10⁻¹⁴ |
| Entire exterior | 7,992 | 0.05797 | 0.05866 |

The peak over all 7,936 exterior cells on the larger vacuum box
is 0.09434 at integer steps. With a random start, the change on the
24 face neighbors reaches 0.7791. These results exclude a sampling
offset as the sole explanation. With Whitney, the physical divergence
change stays below 3.30 × 10⁻¹³ in every group and below 2.14 × 10⁻¹⁴
over the whole exterior.

For the weighted flux the full face uses (M/f) μH, with M the
magnetic storage and f the geometric fraction. The weighted change
stays below 3.16 × 10⁻¹³ for matching in every group and below
1.90 × 10⁻¹⁴ over the whole exterior. The weighted divergences at
the two times agree within 2.83 × 10⁻¹⁵ after normalization.
The measured energy conservation therefore coexists with changes
in the ordinary physical divergence inside the corrected region.

[Summary by region](flux_closure.csv) · [All samples](flux_closure.csv.gz) ·
[Whole exterior](flux_exterior.csv) · [Pooled traces](flux_exterior.csv.gz) ·
[Plot](flux_regions.pdf)

The [element-interior DG measure](divergence.csv) uses the Yee cell
width times the mass norm of the broken divergence divided by the
mass norm of B. It ranges from 4.56 to 17.23 at the final long-run
sample. The normalized interior normal jumps range from 0.55 to 0.79.
Both methods retain nonzero discontinuities. These quantities are
distinct from the change in divergence on host cells.

## Empty boxes and PEC sphere

The main empty-box study used two box sizes, three directions, two
orthogonal polarizations and a one-cell translation. The integrated
residual after coherent subtraction of the uniform Yee field fell in
60/72 cases, with a 2.44 dB median gain. The worst loss was 1.21 dB for
the translated six-cell-wide box at six cells per wavelength, body
diagonal, ψ = 90°. Aligned and graded meshes each improved 14/18 cases.
The worst graded loss was 1.26 dB. All six comparisons using the
accepted pilot meshes improved. Every pair reused the saved connectivity.
The 150 interior probes cover all six sides.

In the [original single-probe test](local_probe.csv) the RMS of the
relative complex residual over seven frequencies fell from 0.592% to
0.365% axially at full Courant. It rose from 0.319% to 0.399% at
45° azimuth. At half Courant the axial and diagonal RMS rose from
0.201% to 0.343% and from 0.131% to 0.382%, respectively. These local
field differences include interference from the entire box.

![Sphere error versus frequency and two-cut examples](sphere.png)

Relative error is the norm of the angular difference in linear bistatic
cross section divided by the norm of Mie over **both cuts together**.
Each cut samples 0–180° at 3° spacing. No pointwise division at pattern
nulls is used. On the original 1.6 ns record the stock 2–5 GHz axial
band RMS falls from 3.67% to 3.21%. This result **reverses at 3.2 ns**,
where the errors are 3.79% and 4.22%. The band statistic gives each
frequency equal weight, as in the
[original benchmark](../../testing/dgtd/subgrid_pec_sphere/README.md).
The arithmetic mean falls from 3.61% to 3.15%. The stock case at 3 GHz
is slightly worse. The coarse 5 mm test uses
a 7.5 GHz Ricker pulse and reports only the listed DFT bins. Its broad
source spectrum requires the under-resolution override. The weakest
incident samples are −1.75 dB (coarse) and −3.87 dB (stock) relative
to their respective maxima, well above the −40 dB rejection threshold.

| Coarse illumination, ψ = 90° | 10 cells, 6.00 GHz | 8 cells, 7.49 GHz | 6 cells, 9.99 GHz |
|---|---:|---:|---:|
| Axial Whitney → matched | 17.94 → 10.48% | 19.42 → 14.03% | 41.63 → 20.43% |
| Face diagonal Whitney → matched | 13.59 → 12.12% | 12.20 → 18.17% | 12.49 → 16.45% |

Over these three frequencies, axial band RMS falls from 28.47% to 15.54%.
Face-diagonal band RMS rises from 12.77% to 15.79%.
Doubling and quadrupling the coarse record and increasing PML thickness
from eight to twelve cells preserve those signs. At 12.8 ns the PML
change shifts the errors by at most 0.025 percentage points. Increasing
the integration grid from 12 × 24 to 18 × 36 changes the integrated
cross section by at most 0.541% and leaves both cuts unchanged.
The object and empty controls
each use their own frozen mesh. The main Mie errors include interface
contamination. Coherently subtracting the empty field is a separate
diagnostic and can change the sign of an apparent improvement.

**Pilot refinement.** The Whitney pilot refined the 2,416-tetrahedron
sphere to between 2,610 and 2,673 tetrahedra, depending on illumination.
On the saved meshes the 3.2 ns axial error falls from 28.29% to 15.31%.
For the face diagonal it rises from 12.76% to 15.76% at ψ = 90° and
from 11.95% to 13.95% at ψ = 0°. The ordinary
[benchmark driver](stock_cli.csv) reproduces the stock run. Across the
45 [CPU/CUDA pairs](sphere_backends.csv) the largest relative L2 difference
in complex far fields for a DG box is 2.21 × 10⁻¹⁴.

[Convergence](sphere_convergence.csv) · [Extended runs](longer_band.csv) ·
[Pilot meshes](refined_runs.csv) · [Refined errors](refined_error.csv)

**Observation time.** In the [longer acquisitions](record_length.csv),
the 450 electric channels in every shorter run agree sample for sample
with the corresponding 51.2 ns record. At 51.2 ns the coarse band RMS
is 28.07% → 15.52% axially and 12.68% → 15.17% diagonally. The final
doubling changes some cuts by up to 1.96% of the norm of Mie. Treat
the last digits of those measurements as window dependent.

![Observation windows and receiver decay](record_length.png)

The stock sphere has a persistent late field near 4 GHz with matching.
At this bin the error reaches 46.15% at 51.2 ns. The corresponding
band RMS values are 3.72% for Whitney and 17.78% with matching.
The two incident spectra change by less than 2 × 10⁻¹¹ in relative
norm from 1.6 ns to 51.2 ns. The 4 GHz pattern itself changes by
30.45% of the Mie norm between the last two windows in this graph.

### Stock sphere through 409.6 ns

![Record dependence over the full 85,076 steps](stock_windows.png)

Each of the four long CUDA acquisitions supplied 34 rectangular DFT
windows. At all 24 independently repeated cutoffs from 1.6 to 51.2 ns
the complex incident fields, far fields, cross sections and receiver
histories agree exactly. The short OpenMP checks differ by at most
9.80 × 10⁻¹⁴ in relative L2. Only the first of the 34 windows favors
the three-row profile on the stock P2 sphere.

| Record | Band RMS, Whitney → matched | 4 GHz error, Whitney → matched | Largest matched pattern change on doubling |
|---|---:|---:|---:|
| 51.2 ns | 3.72 → 17.78% | 3.17 → 46.15% | 30.45% |
| 102.4 ns | 3.71 → 7.93% | 3.16 → 18.68% | 32.80% |
| 204.8 ns | 3.62 → 11.03% | 3.15 → 27.69% | 17.45% |
| 409.6 ns | 3.77 → 12.73% | 3.15 → 32.46% | 7.73% |

The last column uses the Mie norm at each frequency. Averaging the
complex transforms over the final half of the acquisition gives a
decreasing staircase weight to the last samples. This separate
diagnostic gives 3.68% → 11.21% at 409.6 ns. The largest matched
change is still 6.96%. The empty control's integrated cross section at
4 GHz also changes from 8.49 × 10⁻⁷ → 3.26 × 10⁻⁷ m² at 1.6 ns to
8.90 × 10⁻⁷ → 1.91 × 10⁻⁶ m² at 409.6 ns. The last window does
not establish convergence.

The [late receiver spectrum](stock_late_spectrum.csv) peaks near
3.992 GHz in the 3.9–4.1 GHz region with matching. The independent
spacing is 2.46 MHz. A [complex phase check](stock_late_phases.csv)
fits one multiplier to successive 4 GHz far-field increments. Its
effective offset ranges from −8.51 to −9.55 MHz over the three final
doublings, consistent with a beat period on the order of 0.1 μs. The
relative fit residual rises from 16% to 33%, so this simple description
leaves part of the variation unexplained. The same fit to Whitney has
residuals above 95%.

[All windows](stock_windows.csv) · [Independent checks](stock_window_checks.csv) ·
[Taper sensitivity](stock_late_sensitivity.csv) · [Complex patterns](stock_window_patterns.npz)

### Which controls excite the stock sphere's late field?

![P2 and P3 frequency errors and late probe amplitudes](stock_controls.png)

These [controls](stock_control_runs.csv) all use 2,660 host steps
(12.8 ns). The sphere mesh has 2,095 tetrahedra and the empty
mesh has 1,448. P2 uses 18 and 14 fine steps, respectively. P3 uses
30 and 22. The exchange factors below multiply the ramped and capped
value for the selected storage. “Fixed” uses the original fitted
rows. The public option updates C₀ and C₁ for the resolved clock.

| Order and profile | 4 GHz angular RMS | Seven-bin RMS | Bins improved | Median empty gain |
|---|---:|---:|---:|---:|
| P2 Whitney | 3.17% | 3.79% | — | — |
| P2 exchange × 1/16 | 2.92% | 3.57% | 6/7 | 1.09 dB |
| P2 fixed rows only | 2.17% | 2.90% | 7/7 | 3.90 dB |
| P2 fixed rows and exchange × 1/16 | 14.12% | 6.55% | 4/7 | 2.22 dB |
| P2 public three rows | 21.40% | 8.77% | 5/7 | 2.83 dB |
| P2 tensor | 9.43% | 5.37% | 3/7 | 2.71 dB |
| P2 strict face interior | 2.73% | 3.20% | 5/7 | 0.15 dB |
| P3 Whitney | 3.28% | 3.91% | — | — |
| P3 public three rows | 2.39% | 2.85% | 6/7 | 3.45 dB |

Changing storage or exchange separately helps at 4 GHz. Combining
the two introduces a large loss even with the fixed rows. A Hann
window on the last 9.6 ns shows a peak near 4 GHz for that pair and
for the public profile. The plot sums the squared amplitudes of all
450 electric channels, then takes the square root and divides by the
early peak channel-vector norm. The underlying bin spacing is about
104 MHz. Padding the transform by eight improves display sampling only.
The dummy storage control replicates Whitney's complex far field
within 2.21 × 10⁻¹⁵. For the four repeat P2 measurements, the
OpenMP/CUDA differences are below 5.02 × 10⁻¹³ in relative L2.

[Per-bin errors](stock_control_errors.csv) · [Backend checks](stock_control_backends.csv) ·
[Spectra and complex late amplitudes](stock_spectra.npz)

### What the host samples at 4 GHz

The stock host clock samples at F = 207.702 GHz. A component at
4 GHz − F has the same phase at host ticks as a 4 GHz component.
The [fine-clock measurement](stock_fine.pdf) retains all 18 electric
samples per host step on the sphere mesh. The fractions below compare
squared electric amplitudes summed over q at 4 GHz + qF with the same
3.2–12.8 ns taper. They measure local field content. They cannot be
interpreted as transmitted power.

In the public P2 run, the q = −1 term alone accounts for 72.70% of
the volume norm squared and 84.44% of the shared-edge norm squared.
The volume RMS amplitude in that term is 0.03243 V/m. With fixed rows
and the full exchange it is 0.000960 V/m. Reducing the exchange
on those same rows raises it to 0.02929 V/m, a factor of 30.5.
The amplitude for Whitney is about 0.000039 V/m.

![Late electric field concentration on opposite box faces](stock_localization.png)

On the public profile, 99.57% of the q = −1 squared field is in
tetrahedra centered within one host spacing of a DG box face. They
contain 42.3% of the meshed volume. The five largest contributions
sum to 84.06% on 0.162% of that volume. At q = 0 the five largest
account for just 1.87%.
The same localization is visible with the fixed spatial rows and
full exchange, at much smaller absolute amplitude. The maps show
the two y faces with the coordinate origin at the lower DG corner.

For all ten measurements, adding the fine-clock observer left
the host receiver traces and complex far fields identical to the
ordinary OpenMP runs. Independent transforms of 96 raw fine channels
agree with the phase calculation to 1.43 × 10⁻¹² in relative L2.
The empty control illustrates why the magnitude also matters. Its
largest folded volume amplitude is 0.00139 V/m for Whitney at q = −1
and 0.00741 V/m for matching at q = +1. Whitney has a higher folded
fraction in that empty control, 91.0% versus 61.5%.

[Local contributions](stock_cells.npz) · [Concentration](stock_localization.csv) ·
[Harmonics](stock_harmonics.csv) · [Field norms](stock_fine.csv)

### Two localized fast modes

Rebuilding the lossless DG and shared-edge operator on the actual
stock PEC mesh gives two isolated-block modes that account for
**99.85% of the squared q = −1 electric amplitude** with matching.
This measure combines both volume and shared-edge samples in the
electric mass. It applies at the 4 GHz bin of the 12.8 ns record.
The search used the measured field as its starting direction and
targeted two modes. It does not estimate their prevalence in other
geometries.

| Mode | Fast frequency | Folded frequency | Field share | Peak tetrahedron | Volume share in the five probes |
|---|---:|---:|---:|---:|---:|
| 1 | 203.778 GHz | 3.92458 GHz | 59.48% | 1980 | 84.76% |
| 2 | 203.794 GHz | 3.90832 GHz | 40.37% | 886 | 83.60% |

The two eigenvectors are orthogonal in the electric mass. Doubling
the Lanczos length from 6,144 to 12,288 changes the frequencies by
less than 600 Hz. Reapplying the actual curls gives residuals below
3.24 × 10⁻¹⁰ for the dimensionless squared frequencies. These modes
omit the external Yee drive and its back reaction. The measured
coupled peak lies above both folded frequencies.

**What the filter changes.** With the spatial rows held fixed, the
fast operator is identical at both exchange scales. For a mode with
squared angular frequency λ in host-step units, its electric impulse
is multiplied by 1 − aλ, with a equal to the exchange coefficient
divided by the squared host step. Projecting the measured impulse
and its unfiltered reconstruction onto the same two modes gives the
following ratios of vector norms.

| Stock P2, 18 fine steps | Modal impulse retained | Share of folded field in the pair | Window term / impulse in the pair |
|---|---:|---:|---:|
| Fixed rows, full exchange | 4.65% | 99.84% | 416 |
| Fixed rows, reduced exchange | 94.04% | 99.85% | 0.461 |
| Public three-row profile | 94.04% | 99.85% | 0.133 |

The reduction weakens the suppression of these modes. Their measured
amplitude with fixed rows increases by a factor of 30.5. That ratio
also depends on how the exterior field responds. At full exchange
the window term dominates the small modal response, so the filter
factor alone cannot predict the measured ratio.

The [second-difference check](stock_balance.csv) separates the
midpoint impulse from the two terms caused by the changing Hann
weights. Before projection onto the pair, the public profile's
window term has 2.16% of the impulse norm. After projection it has
13.3%. These are vector norm ratios. The terms have different phases.

[Eigenvectors in mass coordinates](stock_modes.npz) ·
[Complex projections](stock_modes.csv) · [Convergence](stock_modes_iterations.csv)

### Following the peak across fine steps

![Fixed-grid angular errors and the moving folded peak](stock_band.png)

The [clock experiment](stock_clock.pdf) reduces the DG step while
keeping the host at full Courant. The source, mesh, receivers and 12.8 ns
record are unchanged. The public interface resolves its weights for
each step. The prediction keeps the frequency of one continuous-time
oscillator fixed and changes only its Verlet time discretization,
starting from the 4 GHz observation at 18 fine steps.

| Fine steps | Prediction (GHz) | Five local DG probes (GHz) | Exterior peak (GHz) | Worst matched Mie bin (GHz) | Error there, Whitney → matched |
|---|---:|---:|---:|---:|---:|
| 18 | 4.000 | 3.995 | 3.995 | 4.000 | 3.17 → 21.40% |
| 20 | 4.191 | 4.177 | 4.177 | 4.175 | 3.42 → 24.28% |
| 24 | 4.438 | 4.412 | 4.412 | 4.425 | 3.81 → 26.26% |
| 36 | 4.747 | 4.724 | 4.711 | 4.725 | 4.24 → 28.04% |

The DG column uses the folded frequency at the five selected tetrahedra.
The 450 exterior channels use the ordinary host frequency. The peaks
are sampled at 13 MHz intervals over 3.7–5.2 GHz with eightfold padding.
Their independent spacing is about 104 MHz. The 96 random DG and edge
channels peak elsewhere. The estimates pertain to the local field
and the exterior signal, with no claim about a volume-wide maximum.

**Why the seven frequencies can mislead.** The 20-step peak sits
between original bins. A follow-up sampled the same 51 frequencies
from 3.75 to 5 GHz for every case. Adjacent 25 MHz samples are
correlated in this record. The 16 extended frequency runs reproduce
all the [overlapping data](stock_band_checks.csv) exactly, including
the complex fields and complete exterior histories.

| Fine steps | Seven original bins, RMS | 51 samples in 3.75–5 GHz, RMS | Samples improved on the denser grid |
|---|---:|---:|---:|
| 18 | 3.79 → 8.77% | 3.76 → 6.12% | 34/51 |
| 20 | 3.80 → 4.60% | 3.77 → 6.27% | 34/51 |
| 24 | 3.82 → 4.42% | 3.76 → 6.95% | 35/51 |
| 36 | 3.77 → 4.63% | 3.75 → 7.42% | 28/51 |

The matched RMS on the original grid nearly halves when changing
from 18 to 24 steps. The denser fixed grid gives a larger RMS and
a larger worst error as the fine step shrinks. Moving the response
away from 4 GHz leaves a substantial error at other frequencies.

[Fine and host spectra](stock_clock_spectra.csv) · [Clocks](stock_clock.csv) ·
[Band results](stock_band_summary.csv) · [Per-frequency data](stock_band_metrics.csv) ·
[Complex fields](stock_band_patterns.npz) · [Plot](stock_band.pdf)

**Do the shapes move too?** At a fixed 4 GHz, the two fast modes
of each clock account for 99.85%, 89.92%, 0.0052% and about 0.0003%
of the squared folded field as n increases. The last two clocks have
very little of that response left at 4 GHz. Repeating the spectral
measurement at the moving peak gives a different answer.

The [spatial check](stock_moving_modes.csv) keeps the original
18-step modes fixed. At each new peak, fit two complex amplitudes
on the two original peak tetrahedra, then predict the other three
without rescaling. With matching, the prediction error on those three
ranges from 3.17% to 4.68% in the electric mass norm. Projecting the
five together onto the fixed pair accounts for over 99.92% of their
squared local amplitude at every peak. With Whitney the corresponding
share ranges from 4.55% to 23.36%.

The fit does poorly on the original random channels. The relative
error is 90–94% on the 48 sampled DG components and 95–102% on the
48 shared-edge samples with matching. The local elements were chosen
after seeing the original distribution. These results describe a
localized field and do not give its global share at the shifted
frequencies. The [complex samples and spatial columns](stock_moving_modes.npz)
retain the random channels as well.

### What happens when the two modes cannot exchange with the host?

A diagnostic on the P2 PEC mesh [projects the two modes out of the
slow impulse and its adjoint readout](../../testing/dgtd/interface_matching/README.md#blocking-exchange-with-the-selected-pair).
The field starts from rest. This changes the exchange only. It leaves
the fast integration and any previously accumulated field intact. The
zero-mask control reproduces every complex bin and all 450 exterior
histories of the public matched solution exactly.

| Fine steps | Original peak | Mie error there, matched → blocked | 51-sample RMS, matched → blocked | Largest remaining error and frequency |
|---|---:|---:|---:|---:|
| 18 | 4.000 GHz | 21.40 → 1.96% | 6.12 → 3.09% | 8.77% at 4.850 GHz |
| 20 | 4.175 GHz | 24.28 → 1.99% | 6.27 → 2.71% | 6.37% at 4.450 GHz |
| 24 | 4.425 GHz | 26.26 → 2.06% | 6.95 → 3.47% | 12.02% at 4.975 GHz |
| 36 | 4.725 GHz | 28.04 → 1.79% | 7.42 → 4.03% | 12.32% at 4.625 GHz |

![Effect on Mie error when the two modes are blocked](stock_isolation.png)

At 18 steps, blocking mode 1 alone lowers the 4 GHz Mie error from
21.40% to 8.65%. Blocking mode 2 alone gives 19.28%. Both contribute
to the measured error. Blocking both reduces the norm of the late
exterior field at the original receiver peak to 0.52%, 0.69%, 0.51%
and 23.50% of its unmodified value at 18, 20, 24 and 36 steps,
respectively. The amplitude ratios use the same 3.2–12.8 ns Hann
window at the receiver peak for each clock.

The intervention removes most of the moving peak at all four clocks.
Other errors remain. At 36 steps the denser-grid RMS is still higher
than Whitney's 3.75%. At 20 steps the seven original frequencies give
4.60% before blocking and 4.72% after it. The intervention requires
modes of the actual mesh and object. It serves as a diagnostic and is
absent from the public profiles.

[Mode controls](stock_isolation.csv) · [Per-frequency errors](stock_isolation_band.csv) ·
[Modal histories and complex responses](stock_isolation.npz) · [Plot](stock_isolation.pdf)

**Observation time with both modes blocked.** Across the 26 original
cutoffs through 204.8 ns, blocking both lowers the seven-bin RMS
relative to both public profiles at every cutoff. The advantage over
Whitney is small, a median of 0.25 percentage points and a minimum of
0.025 points at 192 ns. At 204.8 ns the band errors are 3.62% for
Whitney, 11.03% for matching and 3.54% with both modes blocked.

At 4 GHz the blocked error stays between 1.67% and 2.09%. The original
matched peak at 51.2 ns falls from 46.15% to 1.90%. At 2 GHz the
blocked profile still loses to Whitney on 25 of 26 cutoffs and reaches
7.39% error at 102.4 ns. These two localized modes explain most of the
4 GHz failure. The intervention leaves other scattering errors and
requires eigenvectors specific to this geometry.

![Long acquisitions with and without the two magnetic exchange components](stock_block_windows.png)

[Errors over time](stock_block_windows.csv) ·
[Complex fields, modal drive and readout](stock_block_windows.npz)

### Stock sphere across the full frequency range

![Stock P2 and P3 angular errors over 2–5 GHz with 25 MHz spacing](stock_range.png)

Extending the 25 MHz grid down to 2 GHz gives 121 samples on each
12.8 ns record. The seven-bin improvement at P3 persists. The fixed
spatial P2 control also performs well on this mesh. At P2 the public
profile lowers the median error but increases the RMS because of a
large error near 4 GHz. Equally spaced samples give a different
weight to that peak than the original seven bins.

| Order and control | Band RMS | Largest error and frequency | Sphere wins | Empty wins |
|---|---:|---:|---:|---:|
| P2 Whitney | 3.59% | 5.00% at 2.025 GHz | — | — |
| P2 fixed rows | 2.80% | 3.78% at 2.000 GHz | 117/121 | 121/121 |
| P2 reduced exchange | 3.46% | 5.68% at 2.150 GHz | 97/121 | 107/121 |
| P2 fixed rows and reduced exchange | 4.76% | 21.03% at 3.975 GHz | 76/121 | 80/121 |
| P2 three rows with clock correction | 4.82% | 21.40% at 4.000 GHz | 73/121 | 83/121 |
| P3 Whitney | 3.70% | 5.13% at 2.000 GHz | — | — |
| P3 three rows with clock correction | 2.93% | 4.41% at 2.100 GHz | 102/121 | 120/121 |

The largest P3 regression is 0.63 percentage points at 2.725 GHz.
For fixed rows alone the largest P2 regression is 0.11 points at
3.225 GHz. Each comparison uses its own same-order Whitney control.
The frequencies are correlated measurements of one pulse. A denser
DFT grid does not increase the recorded time or exclude narrow
features between bins.

[Summary](stock_range_summary.csv) · [Per frequency](stock_range_metrics.csv) ·
[Run metadata](stock_range_runs.csv) · [Overlap checks](stock_range_checks.csv) ·
[Complex patterns](stock_range_patterns.npz)

### Coarse-grid controls

**All six illuminations.** The [control matrix](finite_controls.pdf)
has 18 comparisons per control and order. The public profile improved
the empty enclosure in 16/18 at both P2 and P3. The sphere error fell
in 11/18 at P2 and 10/18 at P3. Every sphere regression occurred in a
case where the empty enclosure scattered less. The largest P2 increase
was 5.96 percentage points (face diagonal, ψ = 90°, eight cells).
The largest P3 increase was 6.21 points (face diagonal, ψ = 0°, six
cells). The sphere mesh used 32 and 56 fine steps, respectively,
unchanged within each pair.

At P2, reducing only the exchange improved 18/18 empty cases and
12/18 sphere cases. Its largest increase in sphere error was 0.55
percentage points. Changing only the spatial rows improved 8/18
sphere cases. Tensor and strict face-interior assembly each improved
11/18 with maximum losses of 7.06 and 13.71 points. A dummy profile
using Whitney masses and exchange reproduced the complex far field
within 2.69 × 10⁻¹⁵ in relative L2 norm.

[Leakage plot](empty_box.pdf) · [Complex maps](residuals.pdf) ·
[Box data](boxes_leakage.csv) · [Sphere data](spheres_error.csv) ·
[Sphere PDF](sphere.pdf) · [Meshes and timing](spheres_runs.csv) ·
[Control errors](control_errors.csv) · [Control settings](control_runs.csv)

### Coarse sphere through 409.6 ns

The PEC results below were calculated from the saved complex fields.
All eight PEC records finished. The eight-cell PML controls also
finished. The two matched empty controls with twelve PML cells were
interrupted, so the combined convergence report is incomplete.

With eight PML cells, the sphere's three-frequency RMS falls under
matching at **all 26** axial cutoffs and rises at **all 26** face
diagonal cutoffs. Both use ψ = 90°. The matched axial error grows
after the first few windows. The empty box scatters less in 78/78
axial comparisons but only 72/78 face-diagonal comparisons. The six
losses are all at the most coarsely resolved frequency. The last of
them is 0.19 dB.

| Illumination | 3.2 ns, Whitney → matched | 409.6 ns, Whitney → matched | Mean of nine late cutoffs, Whitney → matched |
|---|---:|---:|---:|
| Axial | 28.47% → 15.54% | 27.37% → 19.29% | 27.58% → 18.44% |
| Face diagonal | 12.77% → 15.79% | 12.93% → 15.52% | 12.79% → 14.48% |

Averaging the complex scattered and incident fields separately over
the nine cutoffs from 204.8 to 409.6 ns applies a taper before
computing cross sections. The last doubling still changes the
matched pattern by up to 4.43% of the Mie norm axially and 4.55%
on the face diagonal. For the single rectangular cutoff these
changes are 5.10% and 7.17%. The sign of the band comparison
is robust on these records. The final values remain sensitive to
the acquisition time.

With twelve PML cells the band comparison still favors matching in
26/26 axial windows and 0/26 face-diagonal windows. The largest change
in either angular pattern on thickening the PML, normalized by Mie,
is 0.105% across all cutoffs. It is below 0.055% at 409.6 ns. With the
thicker PML the largest matched changes on the final doubling are
5.10% axially and 7.17% diagonally. PML thickness has little effect
on the late changes in this test.

The [per-frequency table](coarse_recorded.csv) and [field arrays](coarse_recorded.npz)
contain the completed records from all four `windows-coarse*` directories
listed in [the run log](VALIDATION.md). The error column is the relative
L2 error over both cuts combined and is empty for controls.

## Cost on the cavity meshes

![Single-thread OpenMP and CUDA wall times](cost.png)

The two methods both used 30 fine steps per host step. Each entry
summarizes five warm repeats on identical connectivity. Setup excludes
CUDA compilation or cache lookup. The percentage is the median of the
five **paired** step-time changes, with the full range in brackets.
It can differ from the ratio of the two separate medians.

| Backend and box width | Median setup, Whitney → matched (s) | Median host step, Whitney → matched (ms) | Paired change (%) |
|---|---:|---:|---:|
| CPU, 2 | 0.655 → 0.662 | 18.175 → 18.117 | −0.21 [−0.95, +2.36] |
| CPU, 4 | 1.236 → 1.229 | 78.123 → 77.990 | −0.14 [−4.73, +0.41] |
| CUDA, 2 | 1.104 → 1.084 | 1.227 → 1.221 | +0.86 [−0.50, +1.16] |
| CUDA, 4 | 1.641 → 1.672 | 1.802 → 1.801 | −0.30 [−0.68, −0.05] |

The host step changed by less than 1% in the median on these small
problems. A private material lookup adds 223,344 bytes on this host
grid. Its size scales with the *whole* Yee grid. The largest CPU peak
resident set was 179.6 MiB. Separate GPU measurements found 168 MiB for
the two-cell box with either profile. For the four-cell box the sampled
peaks were 168 MiB for Whitney and 170 MiB for matching. The sampling
interval was about 93 ms, so shorter allocation peaks can be missed.

[Setup and wall times](cost.csv) · [Raw repeats](timing_repeats.csv) ·
[GPU memory trials](device_memory.csv)
