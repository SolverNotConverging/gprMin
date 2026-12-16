# Server handover for three-row Yee–DGTD interface matching

> **Stage B.** The [full-Courant spatial study](runs/dgtd_spatial/README.md)
> uses fixed weights and the original exchange filter. The submitted
> Stage A implementation remains the Whitney baseline.

> **16 December 2026.** See the [server results and data](runs/dgtd_interface_validation/README.md)
> and [unfinished checks](runs/dgtd_interface_validation/VALIDATION.md#stop-status)
> before resuming the original plan below.

**Work on `codex/dgtd-interface-matching` in `SolverNotConverging/gprMin`.** This branch starts at `38555ba3c0094fd34e4d5ddd00b25e34d27bdc5f`. Leave `DGTD_subgrid` and its upstream PR #1079 untouched. The manuscript is paused. The user wants the experiments run on the server, with oblique reflection as the main accuracy test.

## Required division of work

**Main Codex agent** — Keep all work that requires high reasoning. Own the derivation, code changes, mesh and clock choices, test design, launches, troubleshooting, decisions to rerun, interpretation, plotting, reporting and independent final verification. Continue with the next useful task while Luna watches active runs.

**Luna subagent** — Explicitly select `gpt-6-luna` and delegate all long-running simulation monitoring to it. Limit Luna to read-only monitoring. Give it each run's case IDs, exact directories, log and manifest paths, PIDs and command lines when available, expected files and completion criteria. Include any paused processes and their resumption requirements. Update the assignment when starting a new batch.

Use this brief for each monitoring assignment, supplying the actual run details above.

> Check every 30–60 seconds. Report completion, failure or an actionable change. A quiet log alone is inconclusive. Compare expected case IDs with the manifest and completed files. Flag missing outputs, invalid power masks or nonfinite data. Return the failing command and relevant log excerpt for each failure. Leave process control, restarts, file changes and numerical decisions to the primary agent.

The main agent must check process identity from the command line before any authorized process control and verify the final outputs independently. A successful exit code alone cannot establish a valid comparison.

## Objective

**Start here.** Replay the frozen planar calculation, then implement and test the candidate in the time domain. The solver in this checkout still runs the Whitney baseline. The new keyword and benchmark flags below are proposals. No candidate has yet passed a six-face stability test. If time is limited, prioritize a trustworthy comparison at full Courant over additional fitting.

**Overnight plan.** Use the [248 planned cases](runs/dgtd_interface_matching/planned_planar_cases.csv) and [run order below](#overnight-run-order). Complete the pilot first. Once the implementation passes the short checks, start the longer stability jobs early enough to finish. The server has the night for independent follow-ups and reproducibility checks. Save partial results as each pair finishes.

## First commands on the server

Use a clean checkout of this branch and run from the repository root. Check the existing Python and GPU environment first. The [CPU workflow](.github/workflows/pytest.yml) uses Python 3.12 and Gmsh with `libglu1-mesa` on Ubuntu. For a fresh environment install `python -m pip install -r requirements.txt` and `python -m pip install -e '.[dgtd]'`. Use `'.[dgtd,cuda]'` with a working CUDA toolchain. CPU is sufficient for the replay.

```bash
git status -sb
git rev-parse HEAD
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
OUT=$(mktemp -d "$PWD/runs/dgtd-server-XXXXXXXX")
echo "$OUT"
python runs/dgtd_interface_matching/replay.py "$OUT/replay"
python -m pytest -m "not gpu" tests/dgtd
python testing/dgtd/subgrid_stability/run_dgtd.py --host-courant 1.0 --integrator verlet \
  --order 2 --steps 5000 --interval 50 --output "$OUT/baseline-vacuum"
```

Replay **before editing the solver**. It checks frozen sources and inputs, adapts Windows manifest paths in the new directory, and regenerates tables, plots and per-stage logs without refitting. The final command is a short baseline smoke test. The cavity script defaults to **half** Courant, so pass `--host-courant 1.0` explicitly. Use fresh output directories throughout.

## What the existing result means

- Read the [results and plots](runs/dgtd_interface_matching/README.md), [derivation](runs/dgtd_interface_matching/derivation.md) and [prior work](runs/dgtd_interface_matching/literature.md). The model solves the fully discrete equations for a periodic, semi-infinite tetrahedral region in vacuum. It isolates one interface. The same coefficients reduced total reflected power in 96/96 independent oblique TE/TM cases, median **9.44 dB**, minimum **0.34 dB**. The time correction improved 192/192 separate clock cases. These are reference calculations.
- First reproduce **6 host cells per wavelength, 45° TE, azimuth 0°, P3, four fine cubes per host edge, full Courant**. Expect −28.11 dB for Whitney and −46.53 dB for the candidate. Compare complex coefficients at the interface using [joint_reflection.csv](runs/dgtd_interface_matching/joint_reflection.csv), set `original`. At 75° TM the improvement is small. A separate TM case at 7.5 cells, 57° incidence and 42° azimuth lost a little principal-frequency power. Keep both as stress tests.
- The failed Taylor spatial prefilter was removed in `18d7761d`. Leave it out. Keep the Whitney electric projection and the magnetic return adjoint in the revised energy metric. The surviving `filter_weight` controls a **temporal** magnetic kick and readout.

## Implement the candidate

1. Add a keyword-only `interface_matching="none"` to [SubGridDGTD](gprMax/dgtd/user_objects.py), with `"three-row"` as an opt-in research mode. Pass it through the region specification and add `--interface-matching` to the benchmark drivers. Keep `DGTDMesh(match_yee=...)` independent. Start with cubic, homogeneous, lossless, isotropic, nondispersive Yee surroundings and uniform Verlet subcycling. Validate the entire affected stencil, including three exterior cells, sources, TF/SF, ports, surfaces and PML clearance. Report unsupported configurations explicitly. Preserve the baseline's existing one-cell requirement.
2. Use the exact `smaller_diagonal.coeff` array from [joint.json](runs/dgtd_interface_matching/joint.json), reshaped to three rows of `(C, M, R, B)`. The fit exhausted its 100 evaluations. Treat this as a frozen candidate. At a face with exterior x < 0 the tangential E and H rows are at −j and −j−½ in Yee units, j = 0, 1, 2. C and M weight tangential storage. R and B are transverse stiffnesses after eliminating normal H and E. Derive the component updates with the correct half volumes. The baseline rows are `(0.5, 1, 0.5, 1)`, then two rows of ones. Preserve physical material IDs and avoid scaling field samples directly.
3. In [YeeCoupling](gprMax/dgtd/coupling.py) review `_exterior_curl`, `_split_faraday`, `feedback` and `prepare_exchange`. Row 0 touches the fine clock. Rows 1 and 2 also require ordinary host Yee updates on CPU and CUDA. Assemble a single weight per degree of freedom and advance each once. Check the adjoint identities independently with random vectors.
4. Follow [clock_rule.py](runs/dgtd_interface_matching/clock_rule.py) and [derivation §6](runs/dgtd_interface_matching/derivation.md#6-changing-the-courant-factor). Use dimensionless T = c_background Δt_host / Δx and h = T/n. In [runtime.py](gprMax/dgtd/runtime.py), n is **twice** `substeps_per_half_step`. Recompute the bound with the revised masses, then scale the existing ramped, capped exchange coefficient by **1/16** on both kick and readout. Convert `exchange_filter_s2` to dimensionless α by multiplying by (c_background / Δx)² for the formula. Iterate C₀, C₁, bound, α and rounded n to consistency during setup. The reference is T = 1/√3 and n = 120. Use the actual clock for each mesh. Save the resolved weights, profile, step sizes, bound and exchange coefficient in HDF5.

## Test in this order

| Stage | Experiment and evidence |
|---|---|
| 1. Single interface | Build a time-domain strip with periodic transverse phase, or an equivalent independent discrete test. Use the numerical Yee dispersion, the correct staggered E/H phases and a fit at multiple exterior planes to separate incoming and reflected waves. De-embed to x = 0. Exclude the far-end return and verify by changing the record or strip length. Compare with [direct.py](runs/dgtd_interface_matching/direct.py) and the planar data. |
| 2. Angle sweep | Prioritize **10, 8 and 6 cells per wavelength on the host**, P3/r4, full 3-D Courant, both TE and TM. Include 0°, 30°, 45°, 60°, 65°, 70° and 75° incidence at azimuths 0° and 45°. Compare Whitney, temporal reduction alone, the same three spatial rows alone, and both together. Record which weights were held fixed. The archived `current_diagonal` is a separate fit. Repeat selected cases with P4, a refined or irregular DG mesh and host factors 0.5, 0.75 and 0.9. |
| 3. Edges and corners | Compare a face-interior control, directional tensor products and assembly by exterior dual-volume contributions. Start with the dual-volume approach. Check positive masses, work cancellation and the slow and fast stability bounds for actual overlapping stencils. The stock cavity subgrid is only **2×2×2 host cells**. Also test a larger box with genuine face interiors and count the corrected samples. |
| 4. Closed cavities | Extend [SubgridEnergy](testing/dgtd/subgrid_stability/run_dgtd.py) to independently measure the modified invariant using the actual masses. Run short paired vacuum, `--loaded` and `--graded` cases, then long runs up to 500,000 steps for viable configurations. Track post-source drift, growth, magnetic divergence, late spectra and CPU/CUDA agreement. The [archived cavity results](testing/dgtd/subgrid_stability/README.md) cover Whitney only. Test LTS-Verlet separately. |
| 5. Object accuracy | Use the [PEC sphere](testing/dgtd/subgrid_pec_sphere/README.md) and its empty control. Check clearance first. Compare against Mie at fixed mesh, source, host step, duration and observation surface. Keep mesh refinement as a separate study. Record runtime and memory. |

Plot total numerical reflection in dB versus incidence angle for TE and TM. Use power-normalized modes and `10 log10(|R_co|² + |R_cross|²)`. Save complex amplitudes, phase, principal transmitted power, folded-frequency power and balance residual. Check finite values, validity masks where applicable and the noise floor. Keep finite-box scattering separate from the single-interface coefficient. Report regressions and failed runs.

## Overnight run order

The [case CSV](runs/dgtd_interface_matching/planned_planar_cases.csv) contains **planned inputs only**. Each row specifies a direction, resolution and clock. Evaluate both polarizations for each row. A single modal solve can supply both polarizations and all four coupling variants. Cache it by geometry, orientation, frequency, clock and substep count. Repeat the solve if a new stability bound changes that count. Keep a separate column for calculation type, such as half-space, time-domain strip or finite box.

| IDs | Cases | Purpose |
|---|---:|---|
| Y001–Y008 | 8 | Run first with all four controls in the strip and half-space model. Start with Y005 for the −28.11 to −46.53 dB example. Compare complex R, transmitted phase and balance before scaling up. |
| Y009–Y138 | 130 | Complete the 0–75° curves in 5° increments at 6, 8 and 10 host cells per wavelength and 0°, 22.5° and 45° azimuth. Include the pilot rows when plotting. Normal incidence appears once per resolution. |
| Y139–Y170 | 32 | New held-out combinations at 6.4, 7.2, 8.6 and 9.4 cells per wavelength with signed azimuths. Freeze the method and evaluation code before opening these results. Keep all 64 polarization comparisons, including any losses. |
| Y171–Y206 | 36 | Probe grazing angles 76–82°. Report normal flux, longitudinal wavenumber, conditioning and whether the DG fundamental propagates. Separate cutoff cases from the ordinary angle summary. |
| Y207–Y224 | 18 | At host factors 0.5, 0.75 and 0.9, compare fixed coefficients, clock correction and the baseline at the same step. The full-step controls are in the angle sweep. |
| Y225–Y248 | 24 | Vary one of polynomial order and mesh density at a time. Compare P2/P3/P4 at r = 4 and P3 at r = 3/4/5. Here r counts fine cube edges per Yee edge, each cube split into six tetrahedra. |

Run the full matrix with the cheaper half-space solver first where feasible. Extend the independent strip check from the pilot to all 0° and 45° azimuths, then the remaining rows as resources permit. Reserve compute for closed boxes. Several scripts under [the planar study](runs/dgtd_interface_matching) assume P3/r4, integer N or a cached zero-azimuth solution. In a new driver, preserve fractional `host_cpw`, use the requested p, r and clock in the actual operators and record the realized values. A fixed transverse Bloch phase represents different angles at different frequencies. Solve the Yee dispersion separately for each prescribed phase angle.

### Controls that make the comparison interpretable

- **Mechanism.** At full Courant compare baseline rows and frozen candidate rows at each of the two exchange scales, 1 and 1/16. Recompute the cap for the chosen rows. This gives a paired two-by-two comparison. Add the analytical one-row estimate at normal incidence and 45° to show why phase and sideband power matter. Save complex input admittance against the centered Yee target as well as R. Keep the clock-adaptation experiment separate.
- **Measurement error.** Include a uniform Yee continuation through the same source, extraction and termination. Estimate the numerical floor by moving the probes, doubling the usable record and moving the far boundary. Fit at three or more planes, record the fit residual and condition number, and flag near-null signals. Use the fine-clock samples for folded temporal harmonics. In the lossless model check reflected power + P₀ + P_other against one. P₀ includes all spatial branches at the incident frequency. Save the physical plane-wave overlap separately where possible.
- **Convergence.** On the worst and median pilot cases repeat at greater DG resolution and with the outgoing-wave regularizer reduced by a decade. Repeat the empty-box runs on at least three independently generated tetrahedral meshes, including a nonmatching boundary and a graded interior. Reuse exactly the same mesh within each pair. Record hashes, tetrahedron counts, minimum lengths and actual fine steps. Repeat a subset with the existing mesh-refinement pilot, freezing the accepted mesh before comparing methods.

### Additional time-domain experiments

1. **Empty-box contamination.** Adapt [coupling_accuracy](testing/dgtd/coupling_accuracy/README.md), which uses half Courant and one probe by default. Compare uniform Yee, Whitney and the matched box with identical illumination. Use axial, face-diagonal and body-diagonal directions, two orthogonal polarizations and at least two box sizes. Record incident-side, transmitted and lateral probe arrays. Plot complex residual maps and integrated scattered power. Translate the box by one host cell to test interference sensitivity.
2. **Stability under stress.** Run 5,000-step screens, then 50,000 steps and selected 500,000-step full-Courant pairs. Include vacuum, lossless dielectric, PEC inclusion and graded vacuum. Use a source-free random initial state on a small lossless box as an extra check for weakly excited modes. Record seed, post-source invariant drift, late/early energy ratio, divergence and the location of any growth. Check reversibility on the closed lossless system and estimate the largest amplification factors on a tractable small box. Never extrapolate a planar bound to the corners.
3. **Coarse-grid Mie test.** Keep the stock 2–5 GHz sphere as a regression. Its 2.5 mm host still has about 24 cells per wavelength at 5 GHz. For a coarse test, try a 5 mm vacuum host and evaluate at f = c₀/(N Δx) for N = 10, 8, 6, about 6, 7.5 and 10 GHz. Change the source band and DFT frequencies together. One proposed layout uses 64 cells per axis, a centered 16 mm radius sphere, DG box half-width 5 cells, TF/SF half-width 11, NTFF half-width 15 and 8 PML cells per side. Verify clearance, incident power, PML and record convergence. Use axial and oblique incidence. Report empty-box leakage and relative angular RMS error in linear units against Mie. Avoid pointwise relative errors at pattern nulls.
4. **Cost.** On identical meshes, compare setup time, wall time per host step, peak memory, number of corrected samples and DG substeps. Warm up first, synchronize GPU timing and repeat at least three times. Separate compilation and I/O. If the fine step changes, show the total cost and a safe common-step control.

### Evidence to retain for a possible short paper

| Output | Save with it |
|---|---|
| Mechanism plot | Complex target and effective admittance at Y005 and a high-angle TM case, one-row control, phase and sideband fractions. |
| Main figure | Two rows for TE and TM, three columns for 10, 8 and 6 cells per wavelength, identical dB scales and measured strip markers over half-space curves. Show azimuth sensitivity separately. |
| Robustness table | By polarization, report case counts, median and worst paired dB gain, worst absolute return, maximum loss of principal transmitted power and power-balance error. Separate development, held-out and grazing rows. Count normal incidence once for pooled statistics. |
| Validation and cost | Modified energy traces through late time, closed-box leakage or Mie error, uncertainty from repeats, and measured CPU/GPU overhead. |

Store unrounded complex data, plot scripts, vector PDFs and preview PNGs. Define gain as Whitney dB minus candidate dB. Identify the largest regression with its case ID. Show the full planned denominator including failed and invalid cases. Preserve negative results even if the candidate is rejected. No manuscript edits are needed.

## Leave a reproducible result

Record commands, commit, environment, mesh hashes, clocks, logs, completion status and output paths. Keep raw runs separate from the frozen study. Add focused tests alongside [the existing power, curl and energy tests](tests/dgtd/test_dgtd.py). Run the CPU suite again and, with CUDA, `python -m pytest -m gpu tests/dgtd --gpu-device 0`. Summarize the measured gains and worst losses, stability evidence, limitations and next decision in a short Markdown report with CSVs and plots. Keep changes on the research branch. Leave the default at `"none"` pending review.
