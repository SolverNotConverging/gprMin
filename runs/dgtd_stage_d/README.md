# Stage D · Dielectric Yee–DGTD matching

**Keep the production selector vacuum-only.** Local Courant predicts useful changes to the three-row storage in a homogeneous dielectric. An oblique half-space improvement does not guarantee that a six-face box improves. In particular the small P3 box at εᵣ = 9 often gets worse. The results below are research calibrations for cubic lossless isotropic media, μᵣ = 1 and uniform Verlet. This branch leaves the vacuum array, Whitney interpolation, temporal exchange law and production fallback intact.

## Single-interface result

Power includes both reflected polarizations. Gain is 10 log₁₀(P Whitney / P candidate) on each pair. Positive is better. The primary grid uses N = 10, 8, 6 local cells per wavelength, 0–75° in 5° increments and azimuth 0°, 22.5°, 45°. Normal incidence counts once per N. The N = 6, 75°, azimuth 0° principal wave is below cutoff for both materials. Its two polarizations remain in the ledger. The 271 eligible pairs per material include training. The 36 fresh pairs at each material use 18 previously reserved angles and wavelengths outside the grid.

| εᵣ | Profile | Wins / 271 | Median gain dB | Worst gain dB | Median reflected power | Median principal power | Fresh wins / 36 | Fresh median dB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | Whitney | — | — | — | 0.000902 | 0.998870 | — | — |
| 4 | Frozen vacuum | 186 | 3.071 | −30.572 | 0.000371 | 0.999371 | 17 | −0.064 |
| 4 | Free | 264 | 2.000 | −4.496 | 0.000571 | 0.999224 | 35 | 1.975 |
| 4 | Fixed R | 263 | 1.141 | −3.379 | 0.000681 | 0.999135 | 36 | 1.245 |
| 9 | Whitney | — | — | — | 0.000750 | 0.999243 | — | — |
| 9 | Frozen vacuum | 155 | 0.656 | −27.582 | 0.000563 | 0.999427 | 15 | −1.238 |
| 9 | Free | 257 | 1.116 | −5.044 | 0.000560 | 0.999431 | 32 | 1.102 |
| 9 | Fixed R | 247 | 0.452 | −5.977 | 0.000645 | 0.999346 | 32 | 0.368 |

**At N = 10** the free fit wins 90/91 and 87/91 with median gains of 2.001 and 0.911 dB at εᵣ = 4 and 9 respectively. Fixed R wins 91/91 and 81/91. At 55° TM, 45° azimuth the free fit gives −54.79 dB (+1.48 dB) and −53.62 dB (−0.74 dB). The largest free-fit regressions occur close to Whitney nulls. The εᵣ = 4 worst is N = 6, 55° TM, 45° azimuth, ending at −59.16 dB. At εᵣ = 9 it is N = 10, 65° TM, 45° azimuth, ending at −62.43 dB.

Absolute residuals remain important. The largest primary reflected powers fall only from 0.206 to 0.187 and 0.287 to 0.281. The free fit's median paired change in principal transmission is +0.0315 and +0.0160 percentage points. Peak sideband fractions are 0.00108 and 0.000050. On the separate propagating grazing set the free fit wins 38/38 and 34/34, with median gains of only 0.180 and 0.077 dB. See [summary](summary.csv) and [full planar ledger](planar.csv.gz) for each group, cutoff flags, clocks and absolute powers.

![TE and TM at permittivity 4](er4.png)
![TE and TM at permittivity 9](er9.png)

## Storage and clocks

The global step is always Δ/(√3 c₀). The modal local clock is T = 1/√(3εᵣ) and f = c₀/(NΔ√εᵣ). The normalized local factor x = √3 T is used only in wave units. Recomputing the bound, integer clock and exchange coefficient for each profile gives 120, 60 and 40 fine steps for P3/r4 at εᵣ = 1, 4 and 9. The unchanged ramp gives dimensionless α ≈ 0.002111 at 4 and zero at 9. In every time-domain model the Yee stability factor is 1.

Columns below are stored row values. C and M are tangential electric and magnetic masses. R and B are normal magnetic and electric stiffnesses. Each entry lists the three rows from the interface outward. [Full precision fits](fits.json) include every projected seed, termination, objective decomposition, box bounds and training ID.

| εᵣ and family | C | M | R | B |
|---|---|---|---|---|
| 4-free | 0.508519, 1.046181, 0.956781 | 1.036774, 0.978349, 0.984877 | 0.475903, 1.062884, 0.961212 | 1.039620, 0.969229, 0.991151 |
| 4-fixed | 0.513326, 1.001386, 0.990715 | 1.011930, 0.976733, 1.011338 | 0.500000, 1.000000, 1.000000 | 1.009585, 0.974037, 1.016377 |
| 9-free | 0.511061, 1.035501, 0.955877 | 1.037780, 0.974116, 0.988105 | 0.496344, 1.054597, 0.949060 | 1.038419, 0.969435, 0.992146 |
| 9-fixed | 0.504533, 0.995323, 1.000288 | 1.001158, 0.988726, 1.010115 | 0.500000, 1.000000, 1.000000 | 0.999590, 0.987210, 1.013200 |
| 4-electric | 0.505800, 1.008659, 0.991687 | 1.000000, 1.000000, 1.000000 | 0.500000, 1.000000, 1.000000 | 0.996966, 1.000309, 1.002725 |
| 9-electric | 0.501058, 1.002586, 0.996860 | 1.000000, 1.000000, 1.000000 | 0.500000, 1.000000, 1.000000 | 0.998913, 1.000323, 1.000764 |

Each primary fit used 28 waves at N = 10 and 6 with azimuth 0° or 45° and both polarizations. We minimized squared residuals including reflected power divided by Whitney power plus 10⁻⁶, an excess above 0.9 normalized amplitude, lost principal transmission, excess sidebands, absolute phase, two stability penalties and parameter norm. The changes sum to zero for M, R and B. Only C permits net excess. We compared Whitney, vacuum and adjacent-material seeds by training cost. The winning εᵣ = 4 free trial reached its 90-evaluation limit. The other three primary winners converged locally. The hardware tests used the frozen winners. No global optimum is established.

For the two slow blocks the worst transverse squared wavenumber is 8. At K = 4/T² the uniform tridiagonal tail has diagonal d = K − 8 − 2 and unit off-diagonals in magnitude. Its inverse boundary entry solves s = 1/(d − s). Use the decaying root 2/(d + √(d² − 4)) and subtract s on the last retained diagonal. At vacuum s = 1. The smallest fitted planar margins exceed 35 at 4 and 93 at 9. Even the original vacuum check gives positive margins above 0.078 for both families. An independently assembled finite PEC curl on the coarsest refinement grid gives maximum squared slow norms of 0.99637 and 0.44283 respectively, below 4. These are checks on the sampled geometries.

## A continuous material law

The first interpolant is the unique quadratic in x = 1/√εᵣ through the frozen vacuum and two dielectric fits. Its Lagrange basis at x = 1, 1/2 and 1/3 has barycentric weights (3, −12, 9). It improves 39/39 sampled pairs at both 2 and 2.25 with free-fit medians 4.19 and 3.64 dB. At 6.25 it wins 34/39 with 0.90 dB median. Beyond the calibration interval, at 12 and 16, medians drop to 0.20 and 0.07 dB. Do not extrapolate this law in production.

A second test uses shape-preserving cubic Hermite interpolation in x² on the independent storage coordinates. It adds Whitney at x = 0 as a modeling assumption. We compared the two laws on a new 39-pair grid at each of eight unseen permittivities. In both laws the fixed-R branch uses the exact vacuum endpoint, so R can vary between the dielectric and vacuum anchors.

| εᵣ | Quadratic free wins | Median dB | Cubic free wins | Median dB |
|---:|---:|---:|---:|---:|
| 1.44 | 39 | 6.27 | 39 | 5.81 |
| 3.0625 | 39 | 2.57 | 38 | 2.31 |
| 5.29 | 34 | 1.10 | 36 | 1.32 |
| 5.76 | 35 | 0.93 | 35 | 1.20 |
| 6.76 | 32 | 0.76 | 35 | 0.60 |
| 7.84 | 33 | 0.54 | 33 | 0.40 |
| 10.24 | 33 | 0.37 | 33 | 0.44 |
| 14.44 | 27 | 0.09 | 33 | 0.34 |

The clock is discrete even with smooth coefficients. At εᵣ = 2, 2.25, 6.25, 12 and 16 it takes 86, 80, 48, 36 and 30 fine steps. At 6.25 the filter is in the ramp, with α approximately 0.00026 for Whitney and 0.00012 for the free quadratic. These interpolated controls have planar evidence only.

## Flux and the electric-only follow-up

A fixed physical PEC cavity starts with a smooth compact electric field. We kept the same observation distances, physical duration and box dimensions across three refinements per medium. Both discrete and continuum sine-series predictions use c₀/√εᵣ. Electric amplitude is fixed. For H we use the staggered half Faraday step with μ₀, with zero centered H initially. A traveling-wave H would scale by √εᵣ at fixed E. The independent all-Yee traces match the discrete prediction to within 2.2 × 10⁻¹¹ in relative norm.

The ordinary magnetic divergence at the first exterior face layer persists for free weights as the grid is refined. Fixed R reduces it. We therefore fitted a third family with M **and** R fixed to Whitney. It changes only C and B. This leaves each magnetic mass equal to its geometric fraction, including at creases. The table gives the time-aggregated relative ordinary divergence at levels 1, 2, 3 and the finest exterior probe residual relative to uniform Yee.

| εᵣ | Profile | Face level 1 | Level 2 | Level 3 | Probe residual at level 3 |
|---:|---|---:|---:|---:|---:|
| 4 | Whitney | <2e−14 | <2e−14 | <2e−14 | 0.000686 |
| 4 | Free | 0.05562 | 0.05902 | 0.06000 | 0.000521 |
| 4 | Fixed R | 0.00532 | 0.00361 | 0.00289 | 0.000584 |
| 4 | Electric only | <2e−14 | <2e−14 | <2e−14 | 0.000580 |
| 9 | Whitney | <2e−14 | <2e−14 | <2e−14 | 0.000548 |
| 9 | Free | 0.03163 | 0.03292 | 0.03336 | 0.000571 |
| 9 | Fixed R | 0.000518 | 0.000351 | 0.000281 | 0.000545 |
| 9 | Electric only | <2e−14 | <2e−14 | <2e−14 | 0.000540 |

The weighted divergence closes at roundoff. Absolute continuum errors are much larger than interface differences, about 0.09–0.10 even on level 3. The experiment does not establish a higher convergence order. See [refinement](refine.csv) and [electric-only refinement](electric_refine.csv).

The [exploratory electric fit](electric.json) gives 262/271 primary wins at 4 and 230/271 at 9 with medians of 0.649 and 0.155 dB. It is a follow-up to the flux finding. We reserved another 42 polarization pairs per material at N = 6.7, 7.4 and 9.1 for this comparison. The electric fit wins 40/42 and 37/42 with medians of 0.639 and 0.155 dB. The worst losses there are 0.18 dB at each material. The [additional ledger](electric.csv.gz) includes controls on these new directions. The original fresh set was excluded from this follow-up.

## Finite boxes

The [box table](boxes.csv) compares the norm of the exterior phasor difference from the all-Yee reference, divided by the incident norm. These are six-face field residuals, including edges and corners. Each configuration uses the same tetrahedra, step count and probe layout across profiles. We checked the actual resolved profile and rows in HDF5, positive masses, 54 probes with three electric components, finite fields and the incident spectrum mask. Axial, face-diagonal and body-diagonal incidence with two polarizations at each of three wavelengths give 18 comparisons per geometry and medium. CPU and CUDA phasors agree to within 4 × 10⁻¹⁶ in relative norm on the two-cell P3/r2 axial 90° subset across the all-Yee, Whitney, free and fixed-R runs.

The ledger contains 256 runs, including all-Yee references, and 768 wavelength records. Each entry below gives wins out of 18 and median paired change in dB, computed as 20 log₁₀(residual Whitney / residual candidate). Size is the number of host cells per box edge. The resolution ratio r is the number of fine cubes per host cell along one dimension.

| εᵣ | Size | Order / r | Free | Fixed R | Electric only |
|---:|---:|---|---:|---:|---:|
| 4 | 2 | P2 / 1 | 15, +1.451 | 11, +0.342 | 11, +0.194 |
| 4 | 2 | P2 / 2 | 15, +1.481 | 11, +0.354 | 11, +0.198 |
| 4 | 2 | P3 / 2 | 15, +1.485 | 11, +0.359 | 11, +0.210 |
| 4 | 4 | P2 / 1 | 18, +2.431 | 18, +1.440 | 18, +1.230 |
| 9 | 2 | P2 / 1 | 8, −1.079 | 8, −0.356 | 8, −0.091 |
| 9 | 2 | P2 / 2 | 8, −1.091 | 8, −0.355 | 8, −0.090 |
| 9 | 2 | P3 / 2 | 8, −1.096 | 8, −0.355 | 8, −0.090 |
| 9 | 4 | P2 / 1 | 13, +0.839 | 15, +0.210 | 18, +0.253 |

A separate axial CUDA check on a two-cell P3/r4 box uses exactly 60 and 40 fine steps, respectively. At N = 10, 8, 6 the free fit changes the residual by +0.019, +0.809, +1.716 dB at 4 and −2.683, −1.095, +0.547 dB at 9. The small-box regressions survive matching the training mesh and clock. The controls suggest greater sensitivity to box extent than order or mesh ratio in these cases. Changing extent also changes the electrical size and probe-to-face distances, so these data do not isolate the mechanism or establish a minimum safe size.

## Stability and flux

The closed-cavity campaign uses P2 on a two-cell box with an actual homogeneous dielectric throughout, including the graded tetrahedral mesh. The electric energy uses ε₀εᵣ and initial random H uses the material impedance. The dipole frequency scales as 1/√εᵣ. We sampled the independently reconstructed modified energy and compared the common-time magnetic field with the published half-step field. A random initial state need not have zero divergence, so its metric is the change from the first recorded divergence divided by the current field norm. The driven cases start at zero. The [stability ledger](stability.csv) records both fluxes, the largest DG fraction of energy, late energy ratios and receiver spectral peaks. These are sampled diagnostics, not an exclusion of every possible localized mode.

The CUDA campaign covers 5,000 and 50,000 steps on random, driven and graded driven cases for Whitney, free and fixed R, then 500,000 steps on the paired random states. The electric-only follow-up has 5,000-step CPU screens on the random and ordinary driven cases only. It has no long-run qualification.

| εᵣ | Profile | Fine steps | Max relative drift at 500k | Peak ordinary face change | Peak weighted face change |
|---:|---|---:|---:|---:|---:|
| 4 | Whitney | 16 | 1.33e−15 | 4.58e−13 | 4.58e−13 |
| 4 | Free | 16 | 1.11e−15 | 0.0920 | 3.55e−13 |
| 4 | Fixed R | 16 | 1.33e−15 | 0.0132 | 4.05e−13 |
| 9 | Whitney | 10 | 8.88e−16 | 2.76e−13 | 2.76e−13 |
| 9 | Free | 10 | 1.11e−15 | 0.0803 | 3.15e−13 |
| 9 | Fixed R | 10 | 1.33e−15 | 0.00129 | 1.82e−12 |

Across 46 records the travel-time-adjusted late/early exclusive energy ratio ranged from 0.99999 to 1.00011. Peak sampled DG energy divided by modified energy stayed below 1.09%. On the 500k runs that peak was slightly lower in both fitted families than in the paired controls at each εᵣ. The energies remained bounded even where ordinary magnetic flux did not close.

## Recommendation and verification

* **εᵣ = 4** merits further study. For general use, prioritize the electric-only family and include six-face residuals directly in the objective. Free weights offer larger planar gains but persistent first-layer divergence. No family improves every tested small-box configuration.
* **εᵣ = 9** should stay on Whitney. Even the matched P3/r4 small-box check regresses at practical wavelengths. Fit across box sizes before considering a selector based on local clock and geometry.
* **Other dielectrics** remain unsupported by automatic matching. Smooth interpolation is useful for generating candidates. It still needs finite-geometry and long-run checks on intermediate media.

The [Stage C replay](replay.json) reproduced 117 cases and all 468 keyed rows within 8.5 × 10⁻⁹ dB in gain. All 384 primary study waves, 105 additional material waves and 168 transition waves completed. Their maximum power closure error was 2.55 × 10⁻⁷ and the maximum absolute complex strip discrepancy was 2.83 × 10⁻¹³. The 318 electric follow-up waves also passed the 10⁻⁵ and 10⁻⁸ limits. The DGTD suite passed 535 CPU and 70 CUDA tests. The final focused CPU rerun passed 132 tests including two additional Stage D guards. The original automatic and explicit profile tests ran unchanged.

[Reproduction instructions](reproduce.md) cover the research drivers. Raw logs, meshes, manifests, maps and field records remain on the server under `runs/dgtd-stage-d-EYzSJSy8/` in the research checkout based on `64539711`. Only compact evidence is tracked. The isolated process-local adapter is for experiments only. Neither the production selector nor the submitted PR was updated.
