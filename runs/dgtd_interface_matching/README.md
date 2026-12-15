# Can three Yee rows reduce reflection at a DGTD subgrid?

**The planar model says yes.** A single set of coefficients reduced total reflected power in all 96 oblique tests computed after the design was frozen. The median reduction was **9.44 dB**. The weakest was **0.34 dB**. The power transmitted at the incident frequency increased in 95 of 96 cases. We still need a closed-box time-domain test.

[What the literature already covers](literature.md) · [Derivation and checks](derivation.md) · [New cases](fresh_reflection.csv) · [Development cases](joint_reflection.csv)

![Total reflected power for a grid-aligned incidence plane at 6, 8 and 10 host cells per wavelength](comparison.png)

## How the reduction works

A plane wave incident from the Yee grid sees a frequency-dependent ratio of tangential magnetic to electric field at the interface. A perfect continuation of the Yee grid has a specific ratio. Every departure from it can reflect the wave. The target includes the half-cell offset of the final magnetic sample. The DG load includes the entire sequence of fine steps between two exchanges with Yee.

At six host cells per wavelength, 45° TE, and zero azimuth, the target is 0.65843 in vacuum-normalized units. The unmodified load is $0.69652+0.03724i$. The revised load is $0.66149-0.00542i$. These are effective one-port values recovered from the complex co-polarized reflection coefficient with the other polarization allowed to radiate. Both the real mismatch and the out-of-phase term shrink. Total reflected power falls from −28.11 to −46.53 dB.

1. Keep the Whitney electric transfer and the mass-adjoint magnetic return. The new spatial idea is to change where energy is stored in the Yee equations near the join. All coefficients are positive. There is no artificial absorption.
2. Use the first row to adjust the electric and magnetic response. A one-row calculation reduced the normal return from −18.50 to −37.32 dB at six cells per wavelength, but it shifted the principal drive phase from −0.45° to −16.88°. Use two nearby rows to compensate the leading spatial changes. The revised design gives −41.20 dB and +2.29°. The phase is the effective electric drive into the DG region, before spatial projection.
3. Fit the same coefficients to both polarizations and two azimuths. A design fitted to the grid axis alone worsened the diagonal-plane TM return at 65° incidence from −43.31 to −29.40 dB. Including diagonal incidence in the fit brought it to −47.78 dB.
4. Reduce the time-exchange coefficient to 1/16 of its automatic value **after** recomputing the bound for the new masses. This factor is an experimental choice based on the folded-frequency response. It reduces a strong high-frequency contribution seen in the first design. It has no universal optimality claim.

![Grid orientation and the power in other temporal harmonics](stress.png)

## What is new here

I derived the weighted response for the subcycled Yee–DGTD equations and used numerical least squares to obtain this candidate. The [related work](literature.md) includes optimized FDTD coupling, neighboring-cell averages, compatible projections, local stepping and impedance-based grid design. I found no identical construction in this targeted review. Priority for the particular combination is unverified.

I would pursue the combination of a **short lossless interface with a fit to the full time-discrete admittance**, using power in the other temporal harmonics as an explicit acceptance criterion. The clock and field weights interact. Optimizing only the externally reflected wave can hide transmission errors.

## Experimental design

All reported reflection levels are $10\log_{10}(|R_{\rm co}|^2+|R_{\rm cross}|^2)$ with power-normalized modes. The CSV also gives $20\log_{10}|R_{\rm co}|$ in the column **dB**. A reduction of 10 dB is a factor of ten in returned power. Angles are phase angles from the interface normal. Azimuth is measured in the interface plane from the $y$ axis toward $z$. At nonzero azimuth the TE and TM basis uses the discrete tangential wave vector. At normal incidence the two transverse basis states are retained, so those samples should not be read as independent angles.

The host runs at the full 3-D vacuum Courant step. Each Yee edge spans four fine cube edges. Each fine cube contains six tetrahedra. Order P3 uses 120 fine Verlet steps per host step. The P4 control uses 186. The frequency-domain calculation solves for outgoing waves in a periodic, semi-infinite DG lattice. There is no opposite boundary, corner, PML, finite pulse, time gate or subtraction of incident fields. A single solve yields both incoming polarizations. This is a calculation of the fully discrete equations, separate from the production driver.

| Evaluation | Polarization cases | Lower total reflection | Median reduction | Smallest reduction |
|---|---:|---:|---:|---:|
| Samples in the final fit | 56 | 56 | 16.23 dB | 0.41 dB |
| Other development samples | 178 | 178 | 11.38 dB | 0.06 dB |
| New normal-incidence frequency sweep | 80 | 80 | 21.86 dB | 19.81 dB |
| New oblique TE | 48 | 48 | 14.03 dB | 1.94 dB |
| New oblique TM | 48 | 48 | 4.50 dB | 0.34 dB |

The fit used P3, 6 and 10 cells per wavelength, the two polarizations, 0° azimuth at 0° through 70° in 10° steps, and 45° azimuth at 30°, 45°, 55°, 60°, 65° and 70°. The extra development cases influenced design choices, including the choice of time coefficient. The least-squares solver reached its 100-evaluation budget. The candidate is a feasible iterate, with no claim of convergence to a global or local optimum.

After fixing the coefficients I generated 88 further half-space solutions. Forty span 6.05 to 9.95 cells per wavelength at normal incidence. Thirty-six use 6.25, 7.5, 8.75 and 9.75 cells per wavelength and nine new angle pairs. Twelve target the previous weak point at six cells per wavelength and near-diagonal azimuths. The incidence angles and file hashes are in the [independent manifest](independent/manifest.json). The 96 oblique counts come from 48 directions and frequencies with two polarizations each.

The weak case was TM at 6.25 cells per wavelength, 71° incidence and 7° azimuth. One transmission exception occurred for TM at 7.5 cells per wavelength, 57° incidence and 42° azimuth. The principal temporal power decreased by 0.00244 percentage points despite a 7.10 dB reduction in reflected power. Principal temporal power includes all DG spatial branches at the incident temporal frequency. It does not certify the amplitude of the physical DG plane wave by itself.

## Important controls

- Keeping only the time-coefficient reduction gave a median 0.50 dB improvement over all 176 new polarization cases. The revised spatial weights with the original automatic time rule, fitted separately, gave 18.68 dB but increased the incident-frequency transmitted power in only 120 of 176. The selected combined model gave 20.34 dB and increased this power in 175 of 176. This aggregate gives substantial weight to the normal-frequency sweep. Use the oblique table above when judging angular performance.
- At seven cells per wavelength and normal incidence, the first grid-aligned fit sent 3.558% of incoming power to other time harmonics, mainly the sixth folded branch. Holding those same spatial weights fixed and reducing the clock coefficient brought the fraction to 0.143%. The final jointly chosen design gives 0.210%, compared with 0.279% originally.
- Near grazing, absolute reflection remains large. At six cells per wavelength and 75° in the grid-aligned plane, TM only moves from −8.55 to −8.62 dB. The near-cutoff regime remains open.
- The full-Courant cavity archives in the PR test the **baseline**. They provide no time-domain stability result for the proposed weights. The planar checks are in [energy.csv](energy.csv) and [direct.csv](direct.csv).

## How sensitive are the weights to the mesh and time step?

At full Courant the same spatial coefficients reduced reflection and raised principal temporal power in all 90 additional checks at 6, 8 and 10 host cells per wavelength. The other meshes were P2 with four fine cubes per Yee edge, and P3 with three or five. All used grid-aligned incidence planes and the original uniform tetrahedral subdivision pattern. These checks probe density and order. An irregular mesh remains untested. [Mesh comparison](transfer/results.csv)

The full-Courant coefficients transfer poorly to a shorter time step. In a half-Courant pilot they helped in 21 of 30 cases. A leading-order formula updates two electric weights using the change in the magnetic response. It gave lower return in 29 of 30 pilot cases. The remaining change was a 0.0044 dB increase in TM at six cells per wavelength and 70°. This small difference is below the precision I would attach to a physical prediction. [Two-weight derivation](derivation.md#6-changing-the-courant-factor)

I then ran [a separate sweep](clocks/clock_rule.csv) at 6.5, 7.5 and 9.5 cells per wavelength for both polarizations and eight angles from 0° to 72° in a grid-aligned plane. Each comparison uses the Whitney baseline at the same host step. The rule required no additional fit.

| Fraction of full Courant | Lower reflection with fixed weights | Lower reflection with the formula | Median reduction with the formula |
|---|---:|---:|---:|
| 0.50 | 32/48 | 48/48 | 6.66 dB |
| 0.75 | 45/48 | 48/48 | 12.53 dB |
| 0.90 | 48/48 | 48/48 | 12.68 dB |
| 1.00 | 48/48 | 48/48 | 13.16 dB |

The smallest reduction in the sweep was 0.020 dB. The formula leaves the full-Courant design unchanged. A closed-box port or field implementation will still require independent validation.

## Next experiment

Use a periodic transverse mesh in a time-domain strip. At normal incidence, 45° and 65°, recover complex reflected and transmitted amplitudes at two planes. Confirm the transfer phase and inspect the fast field record at the predicted folded frequencies. Then test a vacuum box and a dielectric-loaded closed cavity with all six faces, edges and corners. Check the modified energy on the actual updated masses and compare divergence and late-time spectra. Only then compare PEC sphere errors at fixed mesh, clock and source. Test other Courant steps, mesh gradings and polynomial orders separately before generalizing the coefficients.

## Reproduction and provenance

For this research branch, start with the [server handover](../../DGTD_HANDOVER.md). Run `python runs/dgtd_interface_matching/replay.py runs/planar-replay` from the repository root before editing the solver. Choose a new output directory each time. The driver unpacks [370 radiation maps and the baseline CSV](planar_inputs.zip), prepares portable copies of the original manifests, verifies the inputs and runs all nine analysis stages. The reports appear under `runs/planar-replay/runs/dgtd_interface_matching/`. The original study scripts expect those unpacked inputs.

The planar study is local research. No trial weight is enabled in the PR. All runs use the solver root on PYTHONPATH and a single BLAS thread. The original unmodified DG radiation maps at revision 098368f6 are reused only after verifying their source and result hashes. The projected response is rebuilt using the Whitney policy and reproduces the earlier unfiltered baseline to within $1.4\times10^{-13}$ dB. Additional development cases used revision 18d7761d. The final independent set used revision 237cae1a with identical solver files. The [raw inputs](../dgtd_filter_math/modes/manifest.json), [frequency checks](holdout/manifest.json), [rotated cases](azimuth/manifest.json) and [fresh cases](independent/manifest.json) retain provenance.

For analysis from these stored inputs, run **evaluate.py**, **assess.py**, **fresh.py**, **direct.py**, **energy.py** and **figures.py** in that order with Python from the repository root, using the paths under **runs/dgtd_interface_matching/**. The scripts verify input hashes and recreate the derived files. Use a separate working copy to refit or regenerate data. **weights.py** and **shell.py** implement the original planar response and row parameterization, **oblique.py** and **azimuth.py** add two transverse phases, and **joint.py** fits the alternative rules. **holdout.py** and **independent.py** generated additional radiation maps. The local planar modules in **testing/dgtd/planar_interface/** are required for these analyses.

The primary CSV labels are **Whitney**, **Clock only**, **Axis only**, **current_diagonal** and **smaller_diagonal**. The last one is the recommended experimental candidate. **P0** and **P_other** are fractions of incident power, **gain_total_dB** is baseline minus candidate in dB and **P0_gain_pp** is the change in principal temporal power in percentage points.

For the later sensitivity checks, run **transferability.py --report**, **clock_rule.py**, then **clock_check.py --report**. Their respective inputs are recorded in the [mesh manifest](transfer/manifest.json) and [clock manifest](clocks/manifest.json).
