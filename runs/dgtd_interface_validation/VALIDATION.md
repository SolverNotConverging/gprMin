# Server validation record

Read the [results](README.md) for the measurements and the
[experiment guide](../../testing/dgtd/interface_matching/README.md) for
the full commands on a fresh checkout. All runs were local. The checkout
was clean when the remote branch was fetched.

| Item | Value |
|---|---|
| Repository | [SolverNotConverging/gprMin](https://github.com/SolverNotConverging/gprMin) |
| Local and upstream branch | `codex/dgtd-interface-matching` |
| Base commit | `b23258cc93f90d2bffd5da55ccd3a3de8de20a4b` |
| Separate, unchanged `DGTD_subgrid` | `098368f641a407b549dac0f702ec5a8c7dba22d7` |
| Raw root `$OUT` | `runs/dgtd-server-cZXrXdY3` (server only) |
| Derived results `$D` | `runs/dgtd_interface_validation` |
| Experiment package `$P` | `testing.dgtd.interface_matching` |
| Server | Dual Xeon Silver 4210, 20 physical cores, 40 logical CPUs |
| CUDA | NVIDIA TITAN RTX, nvcc 13.2.51, PyCUDA 2026.1 |
| Python | 3.13.12, gprMax 4.0.2 editable in `.venv`, Gmsh 4.15.2 |
| Numerical stack | NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, h5py 3.16.0, Matplotlib 3.11.2 |

## Stop status

Measurements stopped at 08:09 UTC on 16 December 2026.
The last two 12-cell PML jobs and the CUDA test process exited after
interrupts. No runs remain active. Both `windows-coarse12-axial` and
`windows-coarse12-face` have three complete jobs out of four. Their
matched empty controls were interrupted. The earlier 62-test GPU
selection passed. The expanded rerun passed 59 tests before the stop.

The 204.8 ns fixed-profile comparison has a short CPU pilot only.
The additional 24 × 48 and 36 × 72 angular grids were not run.
The consolidated coarse and angular reports remain unfinished.
The [coarse data](coarse_recorded.csv) cover only completed jobs.
The solver patch, wheel, raw histories and logs remain on the server.
The experiment guide includes commands for the unfinished follow-ups.

## Verify the published data

From the repository root, check the [file hashes](checksums.json) against
the source and data in this checkout with

```bash
python -m testing.dgtd.interface_matching.archive runs/dgtd_interface_validation --check-sources
```

The [batch index](batches.csv) records commands, completed counts,
replacements and the two missing jobs. The [raw file hashes](raw_checksums.json.gz)
refer to the original server files. The index was built from the base
revision and the source changes before committing the results with

```bash
python -m "$P.archive" "$D" --root "$OUT" \
  --interrupted cost-cpu double-all r5-plan pulse-y219-d3072-a pulse-y219-d3072-a2 long-b cpu-screen spheres-gpu mesh-probe-scan \
  --stopped windows-coarse12-axial windows-coarse12-face \
  --meshes boxes spheres cost-gpu refined --check-sources --check-raw "$OUT"
```

## Installation and first checks

The existing Python environment already had the build, DGTD and CUDA
dependencies. The editable install used the local build stack. Additional
requirements came from wheels. The initial inventory is in
`$OUT/environment.txt` and the package list in `$OUT/requirements-final.txt`.
The GPU impulse driver used `$OUT/pulse-venv/bin/python` with
`cupy-cuda13x==14.2.0`. Select a free physical card with
`CUDA_VISIBLE_DEVICES`, keep PCI bus ordering, and pass logical device 0.
The runs used physical devices 1, 2 and 3. Use local writable cache
directories for PyCUDA, CUDA, CuPy and Matplotlib.

```bash
source .venv/bin/activate
python -m pip install --no-index --no-build-isolation -e '.[dgtd,cuda]'
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
```

From `/tmp` with `PYTHONPATH` unset, the virtual environment imported
`gprMax` from this checkout, constructed the default and opt-in regions,
and passed `pip check`. The optional sparse impulse kernel uses Cython
3.3.2, GCC 11.5 and a per-study build directory `$OUT/chain-cache`.
The server compiler flags were `-O3 -march=native -mprefer-vector-width=512
-fopenmp` with `-fopenmp` at link time. The four-sector check in
`pulse-sparse-smoke` compared 1,200 samples per sector with the original
CPU update on a 16-cube strip. The largest absolute difference was
9.13 × 10⁻¹⁷ or less. In `sparse-step-check.log`, the first 450 fine
steps for Y219 sector (0,0) on a 1,024-cube chain agreed with the
3,072-cube GPU response within 1.12 × 10⁻¹⁶. That comparison ends
before a signal can traverse both ways by stencil connectivity.

The unmodified baseline passed 365 CPU tests. The original nine-stage
replay ran before the interface change and again with the reference
coupling isolated in the replay folder. See `replay.log`,
`replay-after.log` and the per-stage logs inside those folders. The
first full-step vacuum run is under `baseline-vacuum`. The held-out
evaluation used the same modal, strip, sweep and coefficient sources as
the pilot, saved under `planar-freeze`. Initial controls and later
clearance checks are distinguished by source hashes and snapshots under
`solver-freeze`.

The [two-case CPU check](../../testing/dgtd/interface_matching/README.md#two-cpu-cases)
repeated both the main improvement and the largest planned regression
at the end of the study. Y005 and Y219 took 9.83 and 19.09 seconds
with two workers. Across 40 records both CSV files matched the
originals byte for byte and all 76 numerical arrays were identical.
See `quick-check.log`.

### Standalone package

The focused change set is `$OUT/solver-only.patch` (25 files, SHA-256
`38482497dcf8a4eb91f343300dd0651a6e1b6b296d3831be72cf593ef8e10851`).
The script `$OUT/solver-freeze/check-wheel.py` created a clean source
tree from the base commit, applied the patch with whitespace checks
and compared all 25 files byte for byte with the working checkout.
It built a wheel offline, installed it into a temporary directory
and checked the imported module locations. Both the wheel smoke test
and two 512-step P2 vacuum runs at full host Courant passed. Each used
100 tetrahedra and 30 fine steps per host step. See `wheel-check.log`.

The server's CPython 3.13 Linux x86-64 wheel is
`$OUT/wheel/gprmax-4.0.2-cp313-cp313-linux_x86_64.whl`, SHA-256
`a6fa2808f80f3a9f35676428cba261b6b84d72f57cf463a3019360cb190adde6`.
The normal project environment remains an editable install.

### Background material scaling

A homogeneous 48-tetrahedron box tests the complete update in the
same medium on both sides of the interface. For relative properties
εᵣ and μᵣ, set d = √(εᵣμᵣ). Multiplying the host step by d and dividing
the source frequency by d keeps the sampled pulse and dimensionless
clock fixed. Multiply the electric dipole amplitude by εᵣ/d to preserve
the electric source term. Compare E and √(μᵣ/εᵣ) H with the vacuum
signals. The five probes sample the exterior, corrected rows, shared
face, interior and transmission side. The comparison uses the L2
norm over time separately for each component.

The first test used (4, 1) and (2, 2) at full host Courant against
vacuum at half Courant. The scaled signals were identical for both
profiles. The filter was inactive in that test. The retained regression
uses (81/64, 1) and (9/8, 9/8) against vacuum at 8/9 Courant, where
both profiles have nonzero exchange. With 16 fine steps per host
step the maximum relative errors were 1.24 × 10⁻¹² for Whitney and
4.92 × 10⁻¹³ for the three-row profile. The dimensionless matched
bound remained 53.59764 and α remained 0.00041696. See `scaling.log`,
`scaling-filtered.log` and `scaling-inspect.log`. The test is
`test_homogeneous_host_and_subgrid_field_scaling`.

## Interrupted runs and recovery

Nine long batches received termination signals or lost their terminal.
There was no numerical failure recorded by their manifests. The original
folders are retained. All repeats used fresh output folders. Monitoring
checked the expected cases, processes, hashes, finite data and masks.
Additional long commands used individual temporary terminals, each with
a log and a file recording the return code.

| Interrupted batch | Complete / planned | Use in the analysis |
|---|---:|---|
| `double-all` | 47 / 246 | Retain the verified 47. Add exactly 199 from `double-rest` and four from `double-pilot`. |
| `r5-plan` | 134 / 164 | Retain the verified 134. Add 30 from `r5-plan-rest` and 60 earlier controls. |
| `cpu-screen` | 13 / 14 | Repeat the matched graded case in `cpu-screen-rest` from step zero. Check agreement through step 4,350. |
| `long-b` | 1 / 2 | Repeat the matched graded case in `long-b-rest`. Check agreement through step 70,550. |
| `spheres-gpu` | 4 / 45 | Repeat all 45 in `spheres-gpu-v2` and compare the four overlapping sets of field files. |
| `mesh-probe-scan` | 15 / 123 | Repeat all 123 in `mesh-probe-scan-v2` and compare hashes for the first 15. |
| `pulse-y219-d3072-a` | 0 / 5 | Repeat in `pulse-y219-d3072-a2` and `pulse-y219-d3072-a3`. The first sector reproduces the response norm at fine step 50,400 exactly. |
| `pulse-y219-d3072-a2` | 2 / 5 | Keep (0,0) and (0,1). Repeat (0,2), (0,3) and (1,1) in `pulse-y219-d3072-a3`. At fine step 16,800 the (0,2) norm matched exactly. See `pulse-a3-overlap.json`. |
| `cost-cpu` | 18 / 24 | Exclude the partial timing. Compare the loaded `cost-cpu-v2` and longer `cost-quiet` data separately. |

Individual manifests record arguments, completion and source hashes.
The table above records verified retries. The report commands that
join split groups on this server use the following options.

```bash
python -m "$P.planar_report" "$OUT" "$D" --double double-pilot double-rest --checkpoints double-all
python -m "$P.margins" "$OUT" --refinement "$D" --r5 r5-plan r5-plan-rest
python -m "$P.polarization" "$OUT" "$D" --double double-all double-pilot double-rest --refinement --r5 r5-plan r5-plan-rest
python -m "$P.mesh_probe" "$OUT" --report "$D" --scan-batch mesh-probe-scan-v2
python -m "$P.stability_report" "$OUT" "$D" --operator-root "$OUT/operators" --timings cost-quiet cost-gpu --memory memory --resume cpu-screen cpu-screen-rest --resume long-b long-b-rest
python -m "$P.cavity_reference" "$OUT" "$D"
python -m "$P.transient_report" "$OUT" "$D" \
  --batches pulse-768 pulse-1152 pulse-y005-d2048 \
  --backend-check impulse-smoke pulse-smoke-gpu --name pulse-traces-deep
python -m "$P.transient_report" "$OUT" "$D/Y219" \
  --batches pulse-y219-d1024-{a,b,c,d,e,f,g,h} pulse-y219-d3072-{a2,a3,b} \
  --symmetry-depth 3072 --reference transfer --name pulse-traces-Y219
python -m "$P.native_strip" "$OUT/operators/native-y005-final" --impulses "$OUT/pulse-y005-d2048"
python -m "$P.native_strip" "$OUT/operators/native-y219" --symmetry-depth 3072 \
  --impulses "$OUT"/pulse-y219-d1024-{a,b,c,d,e,f,g,h} "$OUT"/pulse-y219-d3072-{a2,a3,b}
python -m "$P.native_strip" "$D" --report "$OUT/operators/native-y005-final" "$OUT/operators/native-y219"
circles=("$OUT"/operators/echo-{anchor,fast-sectors,other-y005,other-y219})
python -m "$P.echo_bound" "$D" --report "${circles[@]}"
python -m "$P.echo_response" "$D" --audit "${circles[@]}"
python -m "$P.echo_response" "$D" --traces "$OUT/pulse-traces-deep" "$OUT/pulse-traces-Y219"
```

Use `spheres-gpu-v2` for the CUDA replica wherever the clean-run guide
says `spheres-gpu`. Pass `--cpu-pilot face-controls` when checking
the extra initial CPU control in the coarse factorial report.

The extended coarse measurements use the four combinations of
PML thickness and illumination separately. Each comparison contains
both interface profiles on the original PEC and empty meshes. The
pre-split window scripts are in `solver-freeze/before-split-windows.tar`.
The following commands show the complete design. The individual
simulation commands ran on available devices. The combined report
requires both unfinished empty cases.

```bash
for width in 8 12
do
  for direction in axial face
  do
    python -m "$P.window_sweep" "$OUT/windows-coarse$width-$direction" \
      "$OUT/spheres/meshes" --coarse-pml "$width" --direction "$direction" --factor 128 --gpu 0
  done
done
python -m "$P.coarse_windows" "$OUT" "$D" --references spheres-gpu-v2 longer tails \
  --batches windows-coarse8-axial windows-coarse8-face windows-coarse12-axial windows-coarse12-face
```

The stock controls used 12.8 ns and P2 or P3. Before extending the
controls to additional DG Courant factors, the measurement drivers
were saved in `solver-freeze/before-stock-clock.tar`. The design and
numerical predictions for the additional rates are in
`solver-freeze/stock-clock-plan.md`. The list of five probes added
after examining the first spatial distribution is documented in
`solver-freeze/stock-clock-probes.md`. Every repeat retains the
original random channels. The data collection scripts passed a
synthetic phase, norm and frequency check in `stock-clock-test-v3.log`.
After checking the first two clocks, the 55-frequency study was
specified in `solver-freeze/stock-band-plan.md`. A 334-step pilot
reproduced all seven original frequency samples and the receiver time
histories exactly. See `stock-band-pilot.log` and `stock-band-tests.log`.

All 16 paired fine histories passed the 96-channel transform check.
The largest relative difference was 3.10 × 10⁻¹². All 16 extensions to
55 frequency points gave identical fields at the original seven
frequencies. The 22 independently rebuilt fast operators had maximum
mass symmetry error 2.40 × 10⁻¹⁴. The fine second-difference checks
gave a relative residual below 6.13 × 10⁻¹³ at q = −1. The off-phase
residual stayed below 9.32 × 10⁻¹² and the reconstructed impulse
agreed within 3.91 × 10⁻¹². See `stock-clock-full.log`,
`stock-band-report.log` and `balance-final.log`.

Across the five fast operators, doubling the iteration count to
12,288 moved the two selected folded frequencies by at most 586 Hz.
The maximum residual on reapplying the actual operator was below
3.81 × 10⁻¹⁰. Each matched mode kept the same peak tetrahedron
across the four clocks. The two spatial columns from the 18-step
operator gave a fit condition number of 1.215 on the two selected
tetrahedra. See `modes-report.log`, `moving-report.log` and the
design in `solver-freeze/moving-modes-plan.md`.

The follow-up mode intervention uses a separate OpenMP process and
leaves the public solver unchanged. The plans are in
`solver-freeze/stock-isolation-plan.md` and
`solver-freeze/block-windows-plan.md`. The pilot's nominal 1.6 ns
gives 334 samples including the initial one. The planning note
estimated 333. With a zero mask the 55-bin pilot and its new
receiver histories match the earlier dense pilot exactly. The
independent kick and readout check gives 2.25 × 10⁻¹⁵ relative
difference. Four tests on a dense matrix with unequal masses and
a nonzero initial field passed. See `isolation-pilot.log` and
`isolation-tests.log`. A trial comparison of the first 26 original
window lengths caught a pandas datetime accessor on a numeric column.
After correction the angular errors from recomputed complex fields
and saved cross sections agreed to 8.89 × 10⁻¹⁶ in relative terms.
See `block-report-original.log`.

In all seven 12.8 ns intervention runs the largest discrepancy
between the two projections was below 5.12 × 10⁻¹⁵. The coordinate
norm of an excluded mode, sampled at the magnetic readouts, was at
most 1.91 × 10⁻⁸ of the norm of the corresponding unblocked input
over all half steps. The 18-step control with zero mask reproduced
the unmodified run at every field sample and frequency. The report
reopened the HDF5 controls and checked the saved eigenvector hashes.
See `isolation-report.log` and the [intervention results](stock_isolation.csv).

The extended 18-step mode control ran for 42,539 samples. Its first
2,660 receiver samples, projected drives and readout coordinates match
the original intervention exactly. The maximum coordinate-to-drive
norm ratio over the full run is 7.36 × 10⁻⁸ or less. Recomputing all
26 band errors from complex fields independently of the supplied
cross sections changed them by at most 6.94 × 10⁻¹⁸. See
`block-report.log` and [the long intervention](stock_block_windows.pdf).

The 121-point stock extension in `solver-freeze/stock-range-plan.md`
used four CPU processes, one for each order and target. Across 14 runs,
all 450 electric histories in every run match the seven-bin controls
sample for sample. The four overlapping 55-bin records and 14 seven-bin
records account for 318 frequency comparisons. Every overlapping
complex far field, receiver transform, incident transform, Mie cut
and cross section matched exactly. See `range-report.log` and
[the comparisons](stock_range_checks.csv).

The [dense results](stock_range_summary.csv) motivated the follow-up in
`solver-freeze/stock-factor-plan.md`. The 666-step pilot repeated the
Whitney trajectory and its two DFT cutoffs from the initial CPU test
exactly. All five controls matched their own first 666 samples from
the CPU runs at 12.8 ns. See `factor-pilot-report.log`.

The host strip pilot used Y005 for 96 steps with the 768-cube port.
The first version copied one extra ordinary sample from the setup
volume. On the low face that lookup could wrap to the last array
entry. The revised version copies only the three profile rows and
fills the rest with the known background. It also forms the two
forward differences in Cartesian coordinates. The first version is
in `solver-freeze/before-native-check.tar`. See `native-test.log`,
`native-test-v2.log` and `native-test-final.log`. Both pilots used
identical indices and differed in fields and kicks by at most
5.12 × 10⁻¹⁶. The revised pilot agreed with the reduced update
within 9.75 × 10⁻¹⁵ in the fields and 5.31 × 10⁻¹⁶ in complex R.
The complete Y005 measurement was repeated after sharing box setup
with the harmonic check. All field and kick samples were identical.
See `native-y005-final.log`. The harmonic pilot covered Y005, Y145,
Y193 and Y219. See `native-pilot.log`, `native-periodic-tests.log`,
`native-periodic.log` and `native-periodic-report.log`.

## Failures and controls

* The first matched CUDA smoke test lacked a writable PyCUDA cache
  directory. `gpu-matched-v2.log` records the successful rerun.
  The initial independent energy harness had an indentation error.
  Its corrected run is in `independent-energy-v2.log`.
* The 7.5 GHz pulse on the 5 mm grid triggered the broadband resolution
  guard in preliminary uniform, body-diagonal and PEC trials. The
  estimate at the broad spectral limit was 2.81 cells per phase
  wavelength. The coarse study explicitly enables
  `allow_underresolved=True` and evaluates only the three named DFT
  bins. The stock case keeps the normal guard. See `scatter-yee*.log`,
  `scatter-body*.log`, `scatter-pec*.log` and the per-case logs.
* The first face-interior mask did not account for the Yee half-cell
  offset. Only the initial CPU face controls used that mask. The
  subsequent control matrix uses the symmetric physical coordinates.
  The public profile always uses dual volumes. A preliminary aligned
  operator check used the pandas datetime accessor on a numeric step
  column. The separate `aligned-operator-final.log` records the corrected
  cross-check.
* A diagnostic trial for the long NTFF acquisition read the transform's
  single default direction. The shape check rejected it. The corrected
  version queries the compiled far-field request for all 410 directions,
  checks the final output and compares with independently stopped runs.
  See `window-smoke.log`, `window-smoke-v2.log` and the paired checks.
* Extending the cutoff checks to coarse runs introduced a call to
  `len` on the experiment generator in the analysis script. The stock
  replay caught it before the coarse runs. The check now counts the
  requested time samples. All seven stock tables and all 12 arrays
  reproduce the earlier results exactly. See `windows-verify.log`,
  `windows-verify-v2.log` and `extra-window-tests-v2.log`. After
  allowing separate batches for the two directions, all seven
  tables and all 12 arrays again agreed exactly. See
  `windows-verify-v3.log`.
* A synthetic Fourier test initially gave the late taper 1,999 samples.
  Its 4 GHz test tone fell between Fourier bins. The fixture now makes
  the taper exactly 2,000 samples long (40 cycles) for its assumed
  5 ps step. Both test signals agree at every host tick and the finer
  sampling resolves them. See `stock-clock-test-v2.log`.
* An initial plot preview applied the reference tetrahedron's 1/6
  volume factor a second time to the individual element integrals.
  The preview had the correct normalized shares. The final calculation
  uses the reference mass directly and cross-checks the summed norm
  against the independently computed volume RMS on every mesh.
* The wider CPU suite needed MPI and YAML beyond the installed simulation
  environment. The first isolated subprocesses also lacked Cython.
  The corrected test environment imports the installed package stack via
  a path file in `$OUT/ci-venv`. Local MPI transport needed access to
  host interfaces. A documentation environment in the test tree also
  exposed third-party headers to a source check. The successful reruns
  used host-local MPI transport and kept the docs environment in a hidden
  directory. The test logs retain skipped and expected-failure reasons.

## Independent checks

The CPU workflow ran in two environments. The focused tests use the
editable DGTD and CUDA install. The wider tests use the isolated MPI
environment described above, with the DGTD folder covered separately.
The selections overlap on the grid tests, so the counts should not
be added together.

| Selection | Result | Raw log |
|---|---|---|
| `python -m pytest -m 'not gpu' tests/dgtd tests/grid/test_grid_arrays.py --durations=14` | 555 passed, 64 deselected | `cpu-audit.log` |
| `python -m pytest -m gpu tests/dgtd --gpu-device 0 --durations=12` | 62 passed, 452 deselected | `gpu-final.log` |
| Final extended CUDA rerun | 59 of 64 passed before interruption | `gpu-verified.log` |
| Other CPU unit tests | 7,083 passed, 13 skipped | `cpu-other-unit-v2.log` |
| Other CPU integration tests | 6,582 passed, 85 skipped, one expected failure | `cpu-other-integration-external.log` |

The expected failure concerns classification of a point on an oblique
STEP boundary. The pre-existing test marks that geometric ambiguity.
The GPU tests used physical device 2. After that run, new CPU tests
exercised the archive, optional Cython chain and analysis of the fine
samples. They have no CUDA test cases. Additional tests after
`cpu-complete.log` exercise the electric second difference, the
two-mode calculation and impulse termination estimates. The targeted
checks passed in `modes-tests.log` and `echo-units-v4.log`.
The complete CPU selection next passed 547 tests in `cpu-verified.log`
and 551 tests in `cpu-release.log` after adding the four projection
checks. Four further tests check the PEC dipole limit, a rotation with
mixed incident polarizations and both angular repetition designs.
All 555 tests passed in 989 seconds. An additional selection of 11
window and frequency tests passed after sharing the cutoff validation
between the factorial and main experiments.

The first reversal test exposed a sign assumption in the off-circle
norm estimate. It now uses the absolute radial shift. A second test
passed an angular coordinate as a radial shift in the small synthetic
matrix, causing overflow. The production sampler had the intended
angle and shift. The corrected fixture checks matrix products between
the measured angles. See `echo-units.log` through `echo-units-v4.log`.
The subsequent pulse-fit tests extend both uniform tails and perturb
a causal response to test the feedback and the singular-value guard.
All three passed in `echo-fit-tests.log`.

Each of the 28 short and medium CUDA runs reproduced its part of the
longer trajectory exactly. Both interrupted graded cases also match
their original energy samples byte for byte. The extra uniform Yee
control matches the vacuum box drives sample for sample in HDF5.
See `stability-report-v2.log` and the [cavity measurements](EVIDENCE.md#closed-cavity-trajectories).

The additional flux diagnostic includes cells with magnetic faces
on both clocks. It checks the half-step output against the integer
step obtained from the fast state and the slow half curl. A 500-step
CPU pilot used the vacuum and random pairs. The largest change in
weighted divergence on any group in the pilot was 2.37 × 10⁻¹⁴ or
less. See `closure-pilot.log` and `operators/closure-preview`.

The extended GPU run checked all 14 configurations through step 5,000.
The six slow-face traces and receiver histories agree exactly with the
earlier run. The 21,056 measurements cover both phases, both flux
definitions and four disjoint groups of cells. An independent check
of the grouping recovers 7,992 and 7,936 total exterior cells at
each sample for the two box widths. See `closure.log`,
`closure-report.log` and [the pooled data](flux_exterior.csv).

For Y219 the 1,024-cube strip supplied all 16 ordered transverse
sectors. Under y/z interchange, conjugating the two-port response
with diag(1, −1) recovers the independently computed mirror with
a maximum absolute difference of 1.69 × 10⁻¹⁶ and a relative L2
difference of at most 3.23 × 10⁻¹⁴. The 3,072-cube run supplied ten
independent sectors. The other six are obtained by that symmetry.
Across 156 comparisons the damped transforms of measured impulses
agree with the independent spatial pencil within 7.19 × 10⁻¹⁴.
The actual pulse calculation uses the undamped fields. See
`pulse-y219-report.log`, [the sector checks](Y219/pulse_poles.csv)
and [the symmetry data](Y219/pulse_symmetry.csv).

The pulse audit uses NumPy extended precision, scalar dispersion
bisection, normal equations at both sets of five planes and direct
time sums for the staggered fine harmonics. It imports no solver
or analysis modules. It checked 216 records, 324 fits and 4,080 fine
bin powers. The largest differences are below 1.23 × 10⁻¹⁵ in the
complex reflection coefficients and 2.30 × 10⁻¹⁵ in power. Separate
fits to the 24 compiled profile and face combinations agree within
1.31 × 10⁻¹⁵. See `verify-pulse.log`, `native-host-report.log` and
[the compiled comparison](native_strip.csv).

```bash
export OUT
python "$OUT/solver-freeze/verify-pulse.py"
```

The two-termination estimate includes 56 direct matrix checks and
108 pulse fits. The [fit bounds](pulse_termination_fit.csv) concern
the far boundary alone. See `echo-direct.log` and `echo-fit-report.log`.

As a separate check, `$OUT/solver-freeze/verify-boxes.py` uses
NumPy and pandas without importing any study code. It checks all
4,216 planar records against the original complex arrays and fluxes,
recomputes the paired statistics, reads the 14 longest energy traces
and checks all 40 step-time measurements. It also recomputes the
72 primary leakage comparisons from complex fields and the nine
sphere band errors from the raw far field, incident field and saved
Mie cuts. Every check passed. See `verify-boxes.log`.

```bash
export OUT
python "$OUT/solver-freeze/verify-boxes.py"
```

The updated subgrid user guide and derivation built with Sphinx 5.3.0.
The HTML and LaTeX builders both succeeded with warnings treated as
errors. The generated LaTeX source was checked at build time. The
study figures are separate vector PDFs.

```bash
for builder in html latex
do
  "$OUT/docs-venv/bin/python" -m sphinx -b "$builder" -T -W -aE --keep-going docs/source "$OUT/doc-final-$builder"
done
```

See `doc-final-html.log` and `doc-final-latex.log`.

The independent sphere operators use the same connectivity, revised
masses and clocks as the saved simulations. The assembly ran on CPU 9.
See `sphere-bounds.log`, `operators/scatter/sphere_bounds.csv` and
`sphere-bounds-checked.log`. The report recomputes the checks against
the saved HDF5 hashes. The original sphere assembly script is also in
`solver-freeze/before-sphere-summary.tar` from before adding the report
command. The archive rejects a changed raw file before issuing a new
index. One preliminary inventory was collected while a stock control
was finishing and failed that test. Rechecking the completed file
succeeded. The final index includes all completed jobs and records
both interrupted controls as unfinished.
