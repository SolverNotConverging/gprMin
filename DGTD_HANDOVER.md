# Stage D server handover · Material-dependent Yee–DGTD matching

**Run this work on `codex/dgtd-interface-matching` in `SolverNotConverging/gprMin`.** The user wants the automatic selection rule used in the eventual `DGTD_subgrid` PR update too. This is a research run. Leave `DGTD_subgrid`, upstream PR #1079 and the manuscript untouched. Do not open a new PR. The [original overnight plan](https://github.com/SolverNotConverging/gprMin/blob/69dbdaa9/DGTD_HANDOVER.md) is historical.

**Start with εᵣ = 4 and 9.** Find out whether new spatial weights for each homogeneous dielectric can recover the oblique reflection gains seen in vacuum at full global Courant. Fit, implement the experimental candidates, run the comparisons and return the evidence. Preserve the existing vacuum fit exactly. Use spare overnight capacity for broader tests after both primary fits have results.

## What already works

The research API now defaults to `SubGridDGTD(..., interface_matching="auto")`. **Keep this default for the later PR.** The implementation is already on this branch. See [automatic_profile](gprMax/dgtd/matching.py), [stencil validation](gprMax/dgtd/coupling.py), [storage](gprMax/dgtd/yee_storage.py) and [output metadata](gprMax/dgtd/runtime.py).

* At the full 3-D Yee step, uniform Verlet and cubic cells, auto selects `spatial-only` for a compatible vacuum exterior (εᵣ = μᵣ = 1). It checks three homogeneous, isotropic, lossless, nondispersive exterior layers, the staggered stencil, clearances and ownership. An interior dielectric target is allowed.
* Otherwise auto uses `none` with ordinary one-cell Whitney validation. If that is invalid, the model must still fail. An explicit `none` always forces the baseline. Explicit `spatial-only` currently rejects nonvacuum exteriors. Leave the old experimental `three-row` out of automatic selection.
* Log the selection and verify HDF5 `/dgtd` attributes `interface_matching_requested`, `interface_matching` (resolved), `interface_matching_reason` and actual `yee_storage/rows` when matched. For a new material add the calibration ID and local clock. Test both CPU and CUDA. A fallback must never count as a successful candidate.
* Keep the current vacuum-only policy as the default throughout this study. Exercise dielectric candidates through a separate research path. Test a proposed expanded selector in isolation. Recommend eligible entries for review. Do not silently enable unvalidated media, interpolation or nearest-neighbor extrapolation.

The [Stage B vacuum study](runs/dgtd_spatial/README.md) improved all 273 main planar comparisons through 75°. The [Stage C report](runs/dgtd_stage_c/README.md) found that the same weights improved only 38/73 at εᵣ = 4 and 32/73 at εᵣ = 9. These counts use a smaller grid of angles. Its vacuum control was 75/75. Stage C also found a persistent ordinary magnetic flux residual at the first layer despite excellent weighted-flux closure and energy stability. Read [the theory](docs/source/DGTD_subgrid_theory.rst) before optimizing. The earlier [joint fit](runs/dgtd_interface_validation/README.md) changed temporal exchange and excited localized modes. Keep the original exchange law with its bound recomputed for every candidate. Do not reintroduce the Taylor filter, the 1/16 multiplier or clock-adjusted joint rows.

## Who does what

The primary Codex agent owns the mathematics, code, choices of controls, meshes and clocks, launches, error diagnosis, reruns, interpretation, figures, report and independent final checks. Delegate **all long-run monitoring** to a **`gpt-6-luna`** subagent. Keep working on the next independent task while Luna monitors.

For each batch give Luna its exact run directory, case IDs, manifest and log paths, PIDs and command lines when known, expected files, completion criteria and any paused processes with resumption requirements. Request read-only checks every 30–60 seconds. Require manifest and file checks, finite fields and valid power masks. Report completion, actionable changes or failures with command and log excerpt. A silent log alone says nothing about progress. Luna must not change files, settings or processes. Verify process identity before any authorized process control.

## First commands

Use a clean Linux checkout of the research branch, the server's existing DGTD Python environment and a fresh output directory. Check the branch and stop any checkout operation that would overwrite local work. With CUDA, confirm the intended device is available.

```bash
git status -sb
git branch --show-current
git rev-parse HEAD
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg
OUT=$(mktemp -d "$PWD/runs/dgtd-stage-d-XXXXXXXX")
echo "$OUT"
python -m pytest -q -m 'not gpu' tests/dgtd/test_interface_matching.py tests/dgtd/test_stage_c.py
python -m testing.dgtd.interface_matching.material_sweep "$OUT/replay" --workers 3 >"$OUT/replay.log" 2>&1
```

Delegate the sweep monitoring before launching. Verify `$OUT/replay/manifest.json` has 117 completed, no failed cases, 117 per-case NPZ files and 468 data rows in `materials.csv`. Compare by case ID, profile and polarization against [Stage C](runs/dgtd_stage_c/materials.csv). The replay is a planar calculation and intentionally evaluates the vacuum rows in other media. The raw workstation directory was never pushed. Rebuild missing maps on the server. Never pass a dielectric to the guarded explicit production profile as a workaround.

## Clock and fitting

1. Use `TimeStepStabilityFactor(f=1)` for every primary run. With cubic spacing Δ, set Δt = Δ/(√3 c₀), local T = c₀Δt/(Δ√(εᵣμᵣ)), and frequency f = c₀/(NΔ√(εᵣμᵣ)) for N = 10, 8, 6 **local** cells per wavelength. Keep μᵣ = 1 and zero loss. Use the same exterior medium on both sides of the planar join. No physical Fresnel reflection is expected. Keep the global step fixed. The modal input `host_courant_factor` represents the **local** normalized factor 1/√εᵣ here. Do not set that factor on the actual Yee solver.
2. Use [material_sweep.py](testing/dgtd/interface_matching/material_sweep.py) as the normalization reference. For P3 and four fine cubes per host edge, verify the baseline uses 120, 60 and 40 fine steps per host step at εᵣ = 1, 4 and 9 respectively. Recompute the integer subcycling, bound and exchange weight per candidate. Cache maps by complete wave, discretization and clock signature. Regenerate the radiation, lift and principal-wave maps when the clock changes.
3. Adapt [spatial_fit.py](testing/dgtd/interface_matching/spatial_fit.py) in a new driver. Its `Sample` rejects local factors below one, `fit` assumes 28 training cases, and `margins` uses the vacuum band edge 12. Derive the slow-block bound at the actual T, checking the homogeneous tail closure as well as the 4/T² term. Retain the original vacuum check as a conservative comparison. Validate independently on a small assembled box.
4. Begin with the nine-parameter positive storage family in `pack` and `unpack`. Preserve M, R and B sums, power pairing and the actual exchange rule. Compare Whitney, frozen vacuum rows and new material-specific rows. Fit from both Whitney and vacuum seeds, then try continuation from adjacent T. Save seeds, bounds, objective components, evaluation counts and termination reasons. Do not claim global optimality.
5. Minimize both TE and TM reflected power with a floor near Whitney nulls. Penalize worst regressions, lost principal transmitted power, sidebands and phase error. Include a second family with normal magnetic weights near Whitney. Try fixing R = (0.5, 1, 1) or penalizing the differences of (2R₀, R₁, R₂, 1). Compare gains with the reduction in local flux residual. Check all assembled masses and slow margins.

## Overnight priorities

1. **Freeze the test plan before fitting.** Use the Stage B training angles at N = 10 and 6, azimuths 0° and 45°. Keep N = 8, azimuth 22.5°, additional angles and separate off-grid resolutions for validation. The Stage C cases have been inspected. Reserve fresh directions before fitting and score them once after freezing the coefficients. Keep all below-cutoff, failed and invalid cases in the ledger.
2. **Single planar interface first.** Use P3/r4, both incident polarizations, 0–75° every 5° and all three azimuths. Include 10 cells per wavelength prominently. Report grazing cases separately. Count normal incidence once in pooled statistics. Compute total reflection including cross-polar return in dB and gain as Whitney dB minus candidate dB. Validate the fitted responses against [strip extraction](testing/dgtd/interface_matching/strip.py) and [principal flux](testing/dgtd/interface_matching/transmission.py). Target power closure below 10⁻⁵ and complex strip disagreement below 10⁻⁸. Report absolute reflected power, worst angle and principal transmission too. Retain the 55° TM, 45° azimuth, N = 10 case and near-null regressions.
3. **Finite-box validation.** Adapt [material_box.py](testing/dgtd/interface_matching/material_box.py). Its current reader expects the exact vacuum SPATIAL array. Verify the selected candidate rows instead. Use an all-Yee reference plus matched and Whitney on identical frozen tetrahedra. Include axial, face- and body-diagonal waves, both polarizations, two box sizes, a mesh/order variation and CPU/CUDA agreement. Check masks, incident spectra, mesh hashes and actual clocks. Label this as a six-face field residual. A finite box cannot measure isolated reflection.
4. **Long runs.** Start 5,000-step lossless screens early, then 50,000 and 500,000 steps for promising candidates and paired controls. Adapt [flux_closure.py](testing/dgtd/interface_matching/flux_closure.py) to a dielectric **exterior**. Its existing loaded case has a vacuum interface. Include a random initial state, graded mesh and pulse-driven cavity. Normalize diagnostics for the actual medium. Compare source-free energy drift, late/early fields, localized peaks and ordinary versus weighted flux at common times. Repeat [fixed-physics refinement](testing/dgtd/interface_matching/mesh_convergence.py) with the correct material wave speed. Check electric and magnetic field scaling in the analytical reference.
5. **If capacity remains**, sample εᵣ = 2, 2.25, 6.25, 12 and 16. Compare a discrete calibration table with a smooth fit versus T on unseen intermediate permittivities. Inspect integer clock changes and exchange ramp transitions. Require positive masses, valid power, stable long runs and held-out improvements before recommending any extension. Leave unsupported cases on Whitney. Do not trade primary εᵣ = 4 and 9 validation for a wider sweep.

## Return to the workstation

Run the DGTD CPU and available CUDA tests again. Include automatic versus explicit field equality, vacuum regression, unsupported-material fallback, LTS, reduced-step fallback, moving sources and invalid one-cell geometry. Confirm the current default and intended PR behavior still agree.

Write a compact report in `runs/dgtd_stage_d/`. Include the coefficient tables, per-polarization TE/TM plots against angle in dB, paired medians, worst losses, principal transmission, flux and stability tables, and a recommendation by material. Explain any failed or unfinished work. Keep unrounded arrays, logs, hashes and manifests in the raw directory. Commit and push the research code, tests, report and compact evidence on this research branch only. Leave large raw runs on the server and record their paths. Do not edit the manuscript or update the PR.
