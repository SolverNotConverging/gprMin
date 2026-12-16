# Reproducing the three-row interface study

The [handover](../../../DGTD_HANDOVER.md) defines the experiment. The
[validation report](../../../runs/dgtd_interface_validation/README.md)
links the measured results. The code in this directory runs experiments.
The original joint candidate uses `SubGridDGTD(interface_matching="three-row")`.
The [Stage B experiment](../../../runs/dgtd_spatial/README.md) uses
`interface_matching="spatial-only"` at full Courant. The research API now
defaults to `"auto"`. Use explicit `"none"` for Whitney in paired studies.
The [Stage C report](../../../runs/dgtd_stage_c/README.md) covers the vacuum
fit and its limitations in dielectric exteriors.
For the original validation's source hashes use revision `7a1de0ca`.

## Environment and controls

Run from the repository root with the installed package, Gmsh, NumPy,
SciPy, h5py, pandas and Matplotlib. CUDA jobs also need PyCUDA and a
working CUDA toolkit. The optional fast path in `transient` uses CuPy
on the selected device. It also runs on NumPy without `--gpu`.
Use an empty output directory. Each driver refuses to reuse an existing
batch directory. Set `CUDA_VISIBLE_DEVICES` to an available device before
GPU commands. Logical device 0 means the first visible device.

```bash
python -m pip install -r requirements.txt
python -m pip install -e '.[dgtd,cuda]'
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export MPLBACKEND=Agg CUDA_DEVICE_ORDER=PCI_BUS_ID
OUT=$(mktemp -d "$PWD/runs/dgtd-server-XXXXXXXX")
D="$OUT/report"
P=testing.dgtd.interface_matching
python runs/dgtd_interface_matching/replay.py "$OUT/replay"
python -m pytest -m 'not gpu' tests/dgtd
python testing/dgtd/subgrid_stability/run_dgtd.py --host-courant 1.0 \
  --integrator verlet --order 2 --steps 5000 --interval 50 --output "$OUT/baseline-vacuum"
```

The original replay needs the Git object
`b23258cc93f90d2bffd5da55ccd3a3de8de20a4b` when the live coupling has changed.
It copies the original coupling into the new replay folder and checks the
archived hash. The baseline run above was first made before editing. On
reproduction it checks repeatability of the default. The separate public
solver example and weight definitions are in the
[user guide](../../../docs/source/DGTD_subgrid.rst) and
[theory notes](../../../docs/source/DGTD_subgrid_theory.rst).

## Two CPU cases

After installation, this smaller check reproduces the planned pilot
and the largest planned loss without generating meshes or using a GPU.
Run in the repository root.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
OUT=$(mktemp -d "$PWD/runs/dgtd-server-XXXXXXXX")
python -m testing.dgtd.interface_matching.sweep "$OUT/quick-check" --ids Y005 Y219 --workers 2
python - "$OUT/quick-check" <<'PY'
import csv
from pathlib import Path
import sys
for case, pol in (("Y005", "TE"), ("Y219", "TM")):
    with (Path(sys.argv[1]) / (case + ".csv")).open() as handle:
        for row in csv.DictReader(handle):
            if row["pol"] == pol and row["calculation"] == "half-space":
                print(case, pol, row["model"], round(float(row["total_dB"]), 2), "dB")
PY
```

For Y005 compare Whitney (−28.11 dB) with Combined (−46.53 dB).
For Y219 at half Courant compare Whitney (−63.65 dB) with Clock rule
(−38.00 dB). Combined (−31.82 dB) keeps the weights fixed in this
second case. The CSVs also include the periodic strip and both
polarizations. Use the [benchmark example](../../../docs/source/DGTD_subgrid.rst)
to exercise the time-domain solver on a closed box.

## Planar calculation

Freeze `modal.py`, `strip.py`, `sweep.py`, the input plan, operators and
coefficient module before opening the held-out cases. Each batch records
their hashes. The first task submitted in the pilot is Y005. The two
extra stress inputs are appended to the transfer batch. The matched
clock is resolved for each geometry. Cache entries are local to one
direction, frequency, polynomial order, refinement and host clock and
are keyed by actual fine step count.

```bash
python -m "$P.sweep" "$OUT/pilot" --last 8 --workers 6
python -m "$P.sweep" "$OUT/angles" --first 9 --last 138 --workers 11
python -m "$P.sweep" "$OUT/holdout" --first 139 --last 170 --workers 10
python -m "$P.sweep" "$OUT/transfer" --first 171 --last 248 --workers 10 --stress
python -m "$P.sweep" "$OUT/regularizer" --ids Y002 Y005 Y006 Y007 --workers 3 --eta 1e-9
python -m "$P.sweep" "$OUT/resolution" --ids Y002 Y005 Y006 Y007 --workers 3 --fine-cubes 5
python -m "$P.sweep" "$OUT/loss-eta" --ids Y210 Y219 Y220 Y221 --workers 3 --eta 1e-9
python -m "$P.sweep" "$OUT/loss-r5" --ids Y210 Y219 Y220 Y221 --workers 3 --fine-cubes 5
python -m "$P.sweep" "$OUT/loss-r6" --ids Y210 Y219 Y220 Y221 --workers 3 --fine-cubes 6 --eta 1e-9
python -m "$P.bloch_check" "$OUT" "$OUT/fundamental" --workers 6
python -m "$P.bloch_check" "$OUT" "$OUT/double-pilot" --ids Y001 Y005 Y136 Y219 --double --workers 4
python -m "$P.bloch_check" "$OUT" "$OUT/double-all" --double --workers 8 --exclude Y001 Y005 Y136 Y219
python -m "$P.planar_report" "$OUT" "$D"
python -m "$P.direct_check" "$D"
python -m "$P.transmission" "$OUT" "$D"
python -m "$P.clock_probe" "$OUT/clock-probe" --workers 4
python -m "$P.clock_probe" "$OUT/clock-probe" --check-pair "$OUT/pair-check"
python -m "$P.clock_probe" "$OUT/clock-probe" --report "$D" --pair-results "$OUT/pair-check"
python -m "$P.margins" "$OUT" --control eta
python -m "$P.margins" "$OUT" --control r5
python -m "$P.margins" "$OUT" --report "$D"
# Reuse the r5 pilot, margin and loss repeats. Complete the 224 P3 inputs.
ids=$(python -c 'print(" ".join("Y%03d"%i for i in range(1,171) if i not in (2,5,6,7,136,145)))')
python -m "$P.sweep" "$OUT/r5-plan" --ids $ids --workers 3 --fine-cubes 5
python -m "$P.sweep" "$OUT/r6-plan" --last 224 --workers 6 --fine-cubes 6
python -m "$P.margins" "$OUT" --refinement "$D"
python -m "$P.polarization" "$OUT" "$D" --refinement
for experiment in scan clock eta pair
do
  python -m "$P.mesh_probe" "$OUT" --run "$experiment" --workers 4
done
python -m "$P.mesh_probe" "$OUT" --report "$D"
```

* `modal` uses cell doubling and a condensed fast resolvent. The staggered
  Yee dispersion relation is solved for the specified phase direction.
* `strip` solves the individual fine-time shears with a quasiperiodic
  condition in time. It retains the normal Yee fields, imposes an
  incident characteristic and fits E and H on five planes. Probe planes
  move from 4–8 to 10–14 and the host strip grows from 16 to 32 cells.
  The uniform continuation estimates the numerical floor. The DG load
  here is shared with the modal calculation. There is no returning DG
  wall in this calculation.
* `bloch_check` uses the same reference cell but solves a generalized
  eigenvalue problem for the outgoing subspace. It measures the
  mass-normalized transverse plane-wave overlap and separates physical
  flux from other branches. The double-period solve uses all 2n
  independent samples, both exchange events and all odd bins. This
  check is stronger than repeating one period before the DFT.
* `direct_check` returns to the terminated P1 and P2 systems in the
  archived `direct.py`. The old and revised exchange coefficients and
  step counts come from `direct.csv`. Compare eight host periods of
  the causal port against the full matrix update after a unit impulse.
  Also compare the strip and frequency solutions with the actual finite
  termination. These are small algebraic checks at 42° incidence.
* `transmission` projects the two physical helicities onto mass-weighted
  plane waves with phase origin at x = 0. The TE and TM electric amplitudes
  use unit incident tangential E. Each modal vector is multiplied by its
  left-mode coefficient to cancel arbitrary eigenvector phase. Use the
  discrete flux `P_main` for power. The projected field's continuum power
  is an additional consistency check. At cutoff there is no propagating
  physical phase, so the electric amplitude and phase columns are blank.
* The half-space NPZ arrays contain the two complex incident columns,
  outgoing coefficients, radiation map, trace and power by temporal
  bin. Index 0 is the incident frequency, including spatial branches.
  The column order is TM, TE. The normal phase convention is
  `exp(i k·x − i ω t)` at x = 0. Gain is Whitney dB minus candidate dB.
* `planar_report` checks the planned denominator, every finite value and
  mask, all controls, source and data hashes, amplitudes and power closure.
  Use `--checkpoints` to include fully written results from a stopped
  double-period batch and `--double` for the completed batches covering
  the rest. Missing or duplicate polarization/control rows fail the audit.
* `clock_probe` is a follow-up around Y219. It uses 41 angles at two
  host steps. The check pair is 55.5° at both steps. The additional
  points have their own table and never enter the planned denominator.
* `margins` repeats the entire grazing and shorter-step sets plus seven
  cases chosen after inspecting the gains and principal losses. It reuses
  four verified repeats from each of `loss-eta` and `loss-r5`. One test
  reduces the outgoing regularizer from 10⁻⁸ to 10⁻⁹ and the other fixes
  r = 5, resolving the fine clock and applying the clock rule anew.
  The separate `--refinement` audit uses all 224 original P3/r4 inputs.
  It requires exactly one record per control for each r and compares the
  clock-adjusted profile and the fixed pair at 10⁻⁸ regularization. In
  the mesh figure the weak held-out points are the smallest gains over
  both polarizations at each fractional resolution.
* `polarization` keeps the phase between the two input columns. Use
  `--double double-pilot double-all double-rest` for the server's split
  two-period check. In the power basis, with the TM component first,
  write the full reflection matrix as R and the diagonal centered target
  as Y. The dimensional scaling here has background impedance one. The
  input admittance is √Y (I − R) (I + R)⁻¹ √Y. Its matrix entries appear
  in `admittance.csv.gz`. The scalar Y columns in the original table
  describe a single incident polarization with no incident cross wave.
  For each transmitted bin the code forms the Hermitian part of the
  electric and magnetic cross product matrix including the time offsets.
  The spectral norm of the resulting balance residual tests closure for
  all unit-power inputs, including the off-diagonal terms.

  For a common Jones vector a, the gain uses the ratio
  ‖R₀ a‖² / ‖R₁ a‖² where 0 denotes Whitney. The smallest generalized
  eigenvalue of (R₀† R₀, R₁† R₁) minimizes that ratio. Keeping only
  the real parts of these Hermitian power matrices restricts a to
  linear polarization. A separate calculation using the singular
  values of R₁ R₀⁻¹ checks the unrestricted result. The two-period
  solutions supply a second estimate of both gains. `peak_gain_dB`
  compares the two maximum reflected powers, which can occur for
  different inputs. The `general` and `linear` columns each provide
  the minimizing incident state and the two returns for that same state.
  A mixing angle β and relative phase φ denote (cos β, exp(iφ) sin β).
* `mesh_probe` follows up on a negative TM result at Y090 for r = 5.
  Vary the angle in 0.5° steps at eight cells per wavelength and the
  resolution in 0.05-cell steps at 65°. The two sweeps share their center,
  giving 41 directions or frequencies on each mesh. At the center use a
  second damping level, an independent solve at r = 5 and 6, and additional
  clocks with smaller fine steps. At a common n = 180 use the fixed pair
  across all meshes to hold the spatial rows constant. The exchange cap
  is still mesh dependent.

### Causal pulse on a finite strip

```bash
python -m "$P.transient" "$OUT/pulse-768" --depth 768 --steps 512 --gpu 0
python -m "$P.transient" "$OUT/pulse-1152" --depth 1152 --steps 512 --gpu 0
python -m "$P.transient" "$OUT/pulse-y005-d2048" --depth 2048 --steps 512 --gpu 0
python -m "$P.transient" "$OUT/impulse-smoke" --depth 7 --steps 1
python -m "$P.transient" "$OUT/pulse-smoke-gpu" --depth 7 --steps 1 --gpu 0
python -m "$P.transient_report" "$OUT" "$D" --batches pulse-768 pulse-1152 pulse-y005-d2048 --backend-check impulse-smoke pulse-smoke-gpu
python -m "$P.group_speed" "$D" --points 512 --workers 2
```

This check starts Y005 from rest. The finite DG stack receives a unit
trace impulse in each tangential channel. The four illuminated transverse
Fourier sectors are stepped with the actual fine time spacing. Causal
convolution reuses that response for the shared edge and the two slow
exchange half-kicks. No radiation impedance enters the propagation.
An unbroken Yee line supplies a separate control. A compact modulated
pulse illuminates from 18 and 26 host cells away. The 256 and 512 step
records use respectively shorter and longer source envelopes. The
nominal physical round-trip times exceed both records. The shorter stacks
still show weak, early returns from fast numerical modes. The longest
stack moves the estimated return past the full record. Compare the
measured complex reflection at each depth. Probe planes 4–8
and 10–14 sample the staggered Yee E and H fields. The comparison uses
the center frequency at the specified transverse phase. Other frequencies
in the pulse have different propagation angles.
The tail check independently halves just the time after each source
has ended, with an unchanged excitation and a fixed probe array.
The speed diagnostic samples the directional derivative of every
Hermitian curl eigenvalue over the normal phase, including the time
dispersion of Verlet. These sampled speeds guide the depth choice.
They are not a rigorous bound on propagation.

Each depth saves one impulse file per sector. A restart can use
`--sectors` with just the missing sector names in a fresh directory.
Supply all contributing directories to `--batches`. The report checks
coverage and stores fields, exchange kicks, fine traces, magnetic returns
and spectra under `$OUT/pulse-traces`. Use a new `--name` when repeating
the analysis. Before summation, compare each sector's impulse at six
complex frequencies to the independent Bloch pencil. That diagnostic
uses dimensionless damping 0.16. The actual pulse uses the undamped
kernel. Convolve the measured fine electric trace with that kernel and
align the magnetic return by the half fine step of each folded frequency.
The real cross power uses the same cosine factor and normalization as
the periodic study. Keep finite-window errors, including signed bins.
The uniform control has no DG spectra or logarithmic error against zero.
The `pulse_echo.csv` table reports the largest change in any entry of
the ungated impulse response within each host step (indexed from zero).
`pulse_depth.csv` compares the same full-duration experiment at shorter
and longer depths. It records the first step exceeding 10⁻¹² in the
impulse as well as the change in the actual reflected amplitude and
power measurements.

Repeat at the worst planned shorter-step loss on the higher-resolution
time grid. Y219 illuminates all 16 transverse sectors. Different
subsets can run on different GPUs. For a single device use

```bash
python -m "$P.transient" "$OUT/y219-d1024" --id Y219 --depth 1024 --steps 1536 --gpu 0
sectors=$(python -c 'print(" ".join(f"d3072-m{m}-l{l}" for m in range(4) for l in range(m,4)))')
python -m "$P.transient" "$OUT/y219-d3072" --id Y219 --depth 3072 --steps 1536 --sectors $sectors --gpu 0
python -m "$P.transient_report" "$OUT" "$D/Y219" --batches y219-d1024 y219-d3072 --symmetry-depth 3072 --reference transfer --name pulse-traces-Y219
python -m "$P.pulse_limits" "$D"
```

The pulse sensitivity table uses full-length records. Compare the
shortest and longest stacks at fixed source, then change the source
position or move the probe array on the longest stack. Halving the
observation tail leaves the pulse itself unchanged. For each contrast,
take the maximum absolute change in either complex reflection entry
over the available source positions. The plot shows Y005 TE and
Y219 TM. The CSV retains both polarizations and the other controls.

At 45° azimuth the y and z phases coincide. Swapping these axes permutes
the six tetrahedra and changes the TE sign. Transform an impulse by
multiplying by diag(1, −1) on both sides. The report first checks every
fine sample of every pair on the shorter stack. On the longer stack it
uses this symmetry for the six off-diagonal partners. Running all 16
sectors on both stacks is also supported. In that case omit `--sectors`
and `--symmetry-depth`.

For a CPU subset at depths divisible by 16, `sparse_pulse` uses a
Cython 3 kernel. It retains every nonzero matrix entry and advances
both polarizations in blocks of 16 cubes. The zero padding at the two
ends implements the same termination as the dense product. Each sector
first repeats 1,200 fine steps on a 16-cube strip with both CPU paths.
The relative L2 error and largest absolute difference must both be
below 10⁻¹². The actual report also checks the independent damped
frequency samples and the measured symmetry. For example, on Linux
with GCC, use the following command to generate one sector. Exclude
this sector from the corresponding dense run.

```bash
DGTD_CYTHON_CACHE="$OUT/chain-cache" CFLAGS="-O3 -march=native -fopenmp" \
  LDFLAGS=-fopenmp OMP_NUM_THREADS=4 python -m "$P.sparse_pulse" \
  "$OUT/y219-sector-02" --depth 1024 --steps 1536 --id Y219 --sectors d1024-m0-l2
```

### A bound on the far-end return

```bash
python -m "$P.echo_bound" "$OUT/operators/echo" --workers 4
python -m "$P.echo_bound" "$D" --report "$OUT/operators/echo"
```

This additional check uses the longest depth of each pulse run.
It bounds the effect of the far cut on the measured unit impulse,
before convolution with a source. Angular sampling alone cannot
give this bound. The calculation includes estimates for the gaps
between angles, the discarded spatial coefficients and the two ends.
The inequalities refer to exact arithmetic. Norms are evaluated in
double precision with a 10⁻⁵ relative allowance on the sampled values.
This is a numerical check without interval certification.

Work on a doubly infinite chain in one transverse sector. Include
the fine step h in its mass-normalized curl B. The electric shear
followed by the magnetic shear advances the block state by

```text
A = [ I       −B*    ]
    [ B    I − B B*  ] .
```

The invariant has identity diagonal blocks and off-diagonal blocks
−B*/2 and −B/2. The two ends modify B. Its norm is at most β, the
sum of the local, neighbor and driven-face block norms. Forward and
backward neighbor blocks use disjoint rows and columns. Removing
links cannot increase that neighbor estimate. Thus every nonnegative
power of the bulk, half-line or finite propagator has norm at most
κ = √((1+β/2)/(1−β/2)) provided β < 2.

In the bulk, B is Hermitian. Write its Fourier symbol as
B(z) = L + zS + S*/z. Continue both copies of B in A by this same
formula off the unit circle. The disjoint faces imply S² = 0, so
A(z) has Laurent degree one. For a power m the degree is at most m.
Put z = exp(σ + iθ). The maximum norm Mₘ(σ) is the same for ±σ,
by taking the adjoint and reversing the sign of H. Powers of two
use C = I − B²/2 and P = B initially. At each doubling replace
(C,P) by (2C²−I, 2PC). The diagonal blocks are C ± BP/2, with
off-diagonal blocks −P and P. The Frobenius bound uses
‖B‖ ≤ ‖L‖ + exp(|σ|) ‖S‖.

For angular grid size M and Laurent degree d < M/2, multiply the
largest sampled norm by √(M/(M−2d)) to cover all angles.
To see this, let Dⱼ(x) = Σ exp(ikx) for 0 ≤ k < j. Interpolate with
the discrete mean of the data against the translated kernel

```text
exp(−idx) D_M(x) conj(D_{M−2d}(x)) / (M−2d).
```

The coefficient of every harmonic from −d to d is one, and the
coefficients at their nontrivial translates by multiples of M vanish.
Discrete Cauchy–Schwarz on the product gives the stated factor.

On σ = 0.9, use 320 angles through m = 128, then submultiplicativity.
On σ = 0.4, use 512 angles through m = 2,048. To reduce the interpolation
degree to d, bound the sum of both tails using the larger circle
and its reciprocal. Cauchy's coefficient estimate gives a discarded
norm at most 2 Mₘ(0.9) Σ exp(−0.5 k) over integers k > d. Add this
to the sample bound both before and after applying the interpolation
factor. The reported minimum over d uses the best of valid bounds.
For short powers also use κ exp(σm) by the maximum modulus principle.

For any dyadic block length b, set γ = log(M_b)/b using the computed
upper bound on the inner circle. Let C₀ be the product of
max(1, Mₘ exp(−γm)) over smaller dyadic m. Binary expansion of the
remainder gives Mₜ ≤ C₀ exp(γt) for all integers t ≥ 0. Conjugating
by the exponential spatial weight now bounds a bulk crossing over
at least k cubes by C₀ exp(γt − 0.4 k).

Finally let P and Q be the changes in A from the near and far cuts,
respectively. Their norms are at most 2κ and they act on disjoint
sets separated by at least D−3 cubes at stack depth D. To compare
(A+P+Q)ᵗ with (A+P)ᵗ at the observation end, telescope once in Q.
There are t terms, with one crossing in each direction. For propagation
to the cut under A+P, telescope once in P leaving a bulk crossing
and a bounded half-line power. For propagation back under A+P+Q,
telescope first in P around A+Q and then in Q around A. Each of the
three insertions adds at most the geometric multiplier
J = 1 + 2κ²/(exp(γ)−1). With drive U, every impulse sample through
fine step N is bounded in difference by

```text
h ‖U‖² N (2κ) C₀² J³ exp(γN − 0.8 (D−3)).
```

The driver takes the smallest estimate over b and retains the separate
sector bounds. Double the six off-diagonal Y219 estimates when summing
over all incident sectors. The real-space depth comparison remains a
separate check on the actual reflected coefficients and their accuracy.

### Propagating the termination estimate to the reflection fit

```bash
python -m "$P.echo_response" "$D" --audit "$OUT/operators/echo"
python -m "$P.echo_response" "$D" --traces "$OUT/pulse-traces" "$OUT/pulse-traces-Y219"
```

The audit squares each full 720 × 720 state matrix at the largest
sample of the last power on each circle and halfway to the next
sample. It checks every dyadic power against the block recurrence
and each last norm against its continuous envelope. The probe check
uses the deepest stacks, both sources and both lengths. It repeats
the original fit, the moved probes and the shorter acquisition of
the same pulse. Substitute the actual trace directory names if
using `--name`.

Let ε be the sum of the sector impulse estimates including mirror
multiplicities. Use the matrix operator norm throughout, so both
incident polarizations are included. Write c, m, r and b for the
first row, q for the transverse difference magnitude, T for the
host step and h = T/n. The shared edge adds electric columns to
the normalized fast curl. Its squared norm is bounded using

```text
Γ = (1/m + q²r + Σ ‖U‖²)/c
L_f² = max β² + h² Γ,     ρ_f = 1 − L_f²/4 .
```

Check αΓ ≤ 1. The kick filter then has norm at most one. For a
unit exterior impulse, the initial filtered magnetic state has
norm at most 1/√m. In the staggered invariant, minimizing over H
at fixed E bounds the squared electric norm by the invariant divided
by ρ_f. This bounds every electric drive to the stack. Include the
artificial first drive α/(mch) that implements the initial filter
in `advance_port`. Put D = max(α/(mch), 1/√(mcρ_f)).

For the same exterior impulse, the difference between the two edge
histories solves the half-line system with extra load equal to
the impulse difference convolved with the **finite** drive. This
accounts for feedback without summing absolute values of the feedback
coefficients at every step. At tick i starting at zero, the extra load
is at most (i+1) εD. A normalized electric increment x before a
magnetic shear adds the state (x, h C_f x) of invariant norm ‖x‖.
Summing the increments and reading out the edge bounds its physical
error by X. Using the integrated and centered difference terms in the
filtered readout bounds the port error by V. The instantaneous term
is identical for both depths.

```text
N = nS fine ticks for S host steps
X = h N(N+1) εD / (2c √ρ_f)
V = ((N + 1/2) h + α/h) X / m .
```

The same argument applies to the host. Bound the slow curl by the
maximum absolute row sum of its magnetic Gram matrix, followed by
a square root. Include all boundary stencils and a complete uniform
stencil beyond them. Filtering cannot increase the result. Write L_s
for this bound times T and ρ_s = 1 − L_s²/4. Denote
A = √(1/C₁ + q²b), the norm of the coupling from the slow electric
variables to the boundary impulse before multiplication by T.
In the centered invariant a unit electric jump at the source has
unit norm, including the accompanying magnetic half kick when converting
from staggered variables. Each source sample has norm at most one.
Thus the sum of the exterior impulse norms is at most S²TA/√ρ_s.
Check this independently against the saved impulses.

Convolve the difference in the two readouts with the finite stack's
exterior impulses. This adds at most V S²TA/√ρ_s to the published
boundary field at each step of the half-line system. The resulting
electric increment and final half kick have invariant norm at most
TA times that error. Over S steps the state error is at most
Z = S TA V S²TA/√ρ_s. The uniform probes omit the boundary sample.
Reading the electric and midpoint magnetic variables together, then
summing their DFT, gives a stacked error at most S√(2/ρ_s) Z.

Divide by the smallest singular value of the actual staggered design
matrix to get a common bound g on both fitted matrices. If I and O
are the fitted incident and outgoing matrices and W the diagonal
square root of the numerical admittances, the power-normalized
reflection error is at most

```text
cond(W) (1 + ‖O I⁻¹‖) g / (σ_min(I) − g) .
```

Require a positive denominator. This compares two terminations on
the same finite record. It cannot bound the missing tail of that
record, the error of a monochromatic approximation or floating-point
roundoff.

### Check the shared-edge update in the installed solver

```bash
python -m "$P.runtime_probe" "$OUT"
python -m "$P.runtime_probe" "$OUT" --report "$D"
```

Use explicit P3 Cartesian meshes with four fine cubes per host edge,
each split into six tetrahedra. Drive both transverse channels of a
single slow magnetic kick at the negative x face. The OpenMP runtime
executes the actual kick, filtered readout and five fine Verlet steps.
Apply real and imaginary parts separately, then undo the tangential
half-cell phases at the center. The independent strip evaluation uses
the finite mesh's resolved clock and rows.

Compare the magnetic output and first one, two and three fine steps at
widths four, six and eight, respectively. Each wider face increases
the distance to the crease by one host step in space. Retain later
samples to show the onset of edge contributions. These local comparisons
are separate from the reflection measurements. The supplementary
`cap_sensitivity.csv` holds the radiation maps fixed and re-evaluates the
P3/r4 planar sweep with the global exchange caps and rows from the box.
This isolates the choice of bound without introducing edge diffraction.

### Compiled Yee kernels on the pulse strip

```bash
python -m "$P.native_strip" "$OUT/operators/native-y005" --impulses "$OUT/pulse-y005-d2048"
python -m "$P.native_strip" "$OUT/operators/native-y219" --symmetry-depth 3072 \
  --impulses "$OUT/y219-d1024" "$OUT/y219-d3072"
python -m "$P.native_strip" "$D" --report "$OUT/operators/native-y005" "$OUT/operators/native-y219"
```

This check isolates the ordinary host update. Use a two-cell cubic
subgrid with the same P3/r4 tetrahedra and three exterior cells on
every side. Run setup with each public profile. Collect the coefficient
indices along all six face normals, accounting for the opposite half-cell
offsets at the two ends. Transfer these indices and the runtime lookup
tables to long, narrow Yee strips. Beyond the third cell continue with
the original vacuum index.

Start from rest. The OpenMP kernels advance real and imaginary quadratures
separately. Supply the positive transverse Bloch translates before the
magnetic update and the negative translates before the electric update.
Under a reversal of the normal, the electric and magnetic vectors
transform as polar and axial vectors respectively. The slow feedback
uses Cartesian forward differences of the normal electric component
and the measured tangential fields. Each new half kick drives the
causal port computed from the longest finite DG stack. The two exterior
marchers use the same port. The fine impulse uses its recorded step,
and both marches use the box clock, including the small rounding of the
host step. Each comparison uses the actual box cap and resolved rows.

Compare both excitations at every time and at all 17 interior probe
planes, the incident forcing on every step and the complex 4–8 plane
fit. The saved arrays include the transferred indices and coefficients,
the port and both sets of histories. This check exercises six ways of
orienting the host strip. The actual six-face interaction is measured
separately in the closed-box experiments.

### One harmonic step on all six host orientations

```bash
python -m "$P.native_periodic" "$OUT" "$OUT/operators/native-periodic"
python -m "$P.native_periodic" "$OUT/operators/native-periodic" "$D" --report
```

This is a residual check with a prescribed initial field. Group all
250 cases by host step, order and refinement. Prepare both profiles
on each of the eight configurations, with two host cells per box edge.
Use the measured fine step count n to load the correct radiation map
and the actual box coefficient to compute the modal reflection. Undo
the power normalization. The incident and reflected waves determine
all unmodified tangential fields. Starting at exterior plane 3, continue
these fields inwards using the Ampere and Faraday differences, restoring
both normal components. Independently solve one period of fast shears
for the boundary response and check that it gives the reconstructed
magnetic readout.

Initialize both incident polarizations on the native strips, with
H at the previous half step. Apply the compiled magnetic curl, supply
the new port value, then apply the compiled electric curl. Compare
each ordinary component to its predicted phasor at the new time.
Scale H by the vacuum impedance. Exclude the outermost truncated
stencil. The table keeps the analytical and actual host steps, including
their small rounding difference. The radiation load remains the planar
one. The residual tests the application of the exterior rows and port
to a known field. The pulse separately tests evolution from rest.

## Closed boxes and cost

Start with the two-cell and four-cell vacuum boxes. The strict interior
control leaves a one-cell gap at each crease measured at the actual
staggered location. With only two cells, there is no face interior to
correct. The tensor control multiplies directional ratios. The public
profile sums exterior dual-volume contributions.

```bash
OP="$OUT/operators"
mkdir -p "$OP"
python -m "$P.bounds" "$OP/bounds"
for medium in loaded pec graded
do
  python -m "$P.bounds" "$OP/bounds-$medium" --boxes 2 --material "$medium" --profiles none dual
done
python -m "$P.bounds" "$OP/bounds-aligned" --boxes 4 --material aligned --profiles none dual
python -m "$P.amplification" "$OP/work-p2" --cells 2 --order 2 --reverse-only
python -m "$P.amplification" "$OP/work-p3" --cells 4 --order 3 --reverse-only
python -m "$P.amplification" "$OP/multipliers" --cells 2 --order 2
python -m "$P.amplification" "$OP/multipliers-p3" --cells 4 --order 3
python -m "$P.cavities" "$OUT/cpu-screen" --steps 5000
python -m "$P.cavities" "$OUT/screen-a" --gpu 0 --steps 5000 --cases vacuum loaded pec random
python -m "$P.cavities" "$OUT/screen-b" --gpu 0 --steps 5000 --cases large aligned graded
python -m "$P.cavities" "$OUT/medium-a" --gpu 0 --steps 50000 --cases vacuum loaded pec random
python -m "$P.cavities" "$OUT/medium-b" --gpu 0 --steps 50000 --cases large aligned graded
python -m "$P.cavities" "$OUT/long-a" --gpu 0 --steps 500000 --cases vacuum loaded pec random
python -m "$P.cavities" "$OUT/long-b" --gpu 0 --steps 500000 --cases graded
python -m "$P.cavities" "$OUT/long-c" --gpu 0 --steps 500000 --cases large aligned
python testing/dgtd/subgrid_stability/run_fdtd.py --host-courant 1.0 --steps 500000 --interval 50 --probes --output "$OUT/yee-cavity"
python -m "$P.cavities" "$OUT/lts-screen" --steps 5000 --cases vacuum graded --integrator lts-verlet
python -m "$P.cavities" "$OUT/lts-gpu" --steps 5000 --gpu 0 --cases vacuum loaded pec graded --integrator lts-verlet
python -m "$P.yee_flux" "$OUT/yee-flux" --gpu 0
python -m "$P.yee_flux" "$OUT/yee-flux" --report "$D"
python -m "$P.flux_closure" "$OUT/closure" --gpu 0
python -m "$P.flux_closure" "$OUT/closure" --report "$D" --reference "$OUT/yee-flux"
python -m "$P.flux_regions" "$D"
python -m "$P.cost" "$OUT/cost-cpu-v2" --cpu 18 --steps 120 --warmup 20 --repeats 5
python -m "$P.cost" "$OUT/cost-quiet" --cpu 18 --steps 300 --warmup 30 --repeats 5 --mesh-bank "$OUT/cost-cpu-v2"
python -m "$P.cost" "$OUT/cost-gpu" --steps 1000 --warmup 100 --repeats 5 --gpu 0
python -m "$P.cost" "$OUT/memory" --steps 1000 --warmup 100 --repeats 3 --gpu 0 --mesh-bank "$OUT/cost-gpu" --sample-peak
python -m "$P.stability_report" "$OUT" "$D" --operator-root "$OP" --timings cost-quiet cost-gpu --memory memory
python -m "$P.cavity_reference" "$OUT" "$D"
```

The slow check computes the top squared singular value of the finite
mass-normalized Yee curl before exchange contraction. The fast check
bounds the DG block norm using the local Maxwell kernel on a colored
basis, verifies its action on a random vector, and adds the shared-edge
bound. The small amplification test advances each basis vector with the
actual integrator and diagonalizes the resulting one-step map.

The cavity driver samples every 50 steps and on the first and final
step. The invariant uses the original clipped geometric incidence, the actual
exterior storage masses, synchronized boundary H, and separate fast
and slow shear corrections. The baseline is the median at 2–6 ns.
The growth check and post-excitation diagnostics are independent of
the invariant plot. Each longer trajectory must reproduce the sampled
invariant and all six receiver channels of every shorter run. The
broken magnetic divergence uses the DG mass
norm of the element-interior derivative times the Yee spacing divided
by the mass norm of B. Normal jumps use the interior face mass norm.

The separate `yee_flux` check includes only Yee cells with six slow
magnetic faces at the same half step. It tracks the forward difference
of the physical magnetic field and of the field multiplied by its
directional storage factor. The permeability cancels in this vacuum
exterior. The divisor is the field L2 norm formed by averaging the two
squared face values of each component in each cell. A random start
already has nonzero divergence, so the change is measured from step 1.
The source-driven runs start at zero. Neither measure includes cells
straddling the two clocks. The receiver traces are checked against the
5,000-step cavity screens.

The `flux_closure` check adds every exterior cell that touches a DG
face or edge. It repeats the slow diagnostic and compares those traces
and the receivers with the first run. Use two field samples at each
output step. The first uses the published H at the common half step.
The second uses the synchronized fast H and brings the remaining faces
to the integer time with a half Faraday increment using the new E.
The cavity exterior has no magnetic sources or absorbing layers.

For a magnetic sample with geometric exterior fraction f and storage
mass M, Faraday multiplies the ordinary oriented curl by f/M. The
full-face flux through the exterior cell therefore uses (M/f) μH.
This distinction matters on the box surface, where f = 1/2. Each
fast shared-edge update, including both filter corrections, is a
weighted curl of an electric field supported on shared edges. All
exterior magnetic faces incident to those edges use the fast clock.
Taking the difference of the weighted face fluxes cancels each
edge contribution around a cell.

For the remaining electric samples the two half impulses on the
fast faces immediately before and after a host magnetic update
together use the same E as that update. From one published half
step to the next they complete the full curl. From a half step
to an integer step the single impulse is paired with the half
increment on the slow faces. Both constructions give the same
weighted divergence. The test measures this difference separately
from the change over time, including the random initial state.
One ring of cells touching only box corners uses six slow faces.
No DG interior cell enters this diagnostic.

The exterior result pools squared norms over the disjoint groups
before taking the square root. For each group g let s_g be its
physical face norm and d_g its reported normalized change. Then
the whole-exterior measure is √(Σ s_g² d_g² / Σ s_g²). The check
uses all 7,992 or 7,936 exterior cells, including cells far from
the interface. Take the largest sample only after this pooling.

The isolated `lts_cavity` experiment uses the real local stride assignment
and block-rounded fine count on closed boxes. The public matched profile
accepts only uniform Verlet. The timing driver uses frozen connectivity,
alternates method order, discards trial zero, synchronizes CUDA and
excludes warmup, compilation and file output from the step time.
`--cpu` optionally pins a worker to an allowed logical CPU. Replace
18 with an available CPU on a different system. The memory
batch samples that process through startup and shutdown. Use the memory
batch only for memory statistics. A sampled GPU peak can miss brief
allocations.


## Finite-box scattering

```bash
python -m "$P.scatter_batch" "$OUT/boxes" --groups empty meshes pilot --gpu 0
python -m "$P.scatter_batch" "$OUT/spheres" --groups stock sphere record pml quadrature
python -m "$P.scatter_batch" "$OUT/spheres-gpu" --groups stock sphere record pml quadrature --mesh-bank "$OUT/spheres/meshes" --gpu 0
python -m "$P.scatter_batch" "$OUT/longer" --groups long-record stock-record --mesh-bank "$OUT/spheres/meshes" --gpu 0
python -m "$P.scatter_batch" "$OUT/refined" --groups refine-sphere --gpu 0
python -m "$P.scatter_batch" "$OUT/tails" --groups stock-tail coarse-tail --mesh-bank "$OUT/spheres/meshes" --gpu 0
for mode in none three-row
do
  python -m testing.dgtd.subgrid_pec_sphere.run_dgtd --interface-matching "$mode" --host-courant 1 --output "$OUT/stock-cli/$mode"
  python -m testing.dgtd.subgrid_pec_sphere.run_dgtd --interface-matching "$mode" --host-courant 1 --output "$OUT/stock-cli/$mode" --empty
done
for mode in none three-row
do
  python -m testing.dgtd.coupling_accuracy.diagnostics projection --interface-matching "$mode" --output "$OUT/projection-$mode"
  for f in 0.5 1.0
  do
    python -m testing.dgtd.coupling_accuracy.diagnostics reflection --host-courant "$f" --interface-matching "$mode" --output "$OUT/local-probe/$f-$mode"
  done
done
python -m "$P.finite_report" "$OUT" "$D" --batches boxes spheres longer refined tails --replica spheres-gpu --stock-cli stock-cli --local-probe local-probe
python -m "$P.duration_report" "$OUT" "$D" --batches spheres-gpu longer tails
python -m "$P.factorial" "$OUT/p2-controls" "$OUT/spheres/meshes" --order 2 --gpu 0
python -m "$P.factorial" "$OUT/p3-controls" "$OUT/spheres/meshes" --order 3 --gpu 0 --variants
python -m "$P.factorial_report" "$OUT" "$D" --batches p2-controls p3-controls
python -m "$P.sphere_bounds" "$OUT" "$OP/scatter" --batches spheres p3-controls refined
python -m "$P.sphere_bounds" "$OUT" "$OP/scatter" --report "$D"
python -m "$P.factorial" "$OUT/stock-controls" "$OUT/spheres/meshes" --order 2 --stock-record 8
python -m "$P.factorial" "$OUT/stock-order" "$OUT/spheres/meshes" --order 3 --stock-record 8 --variants
python -m "$P.factorial_report" "$OUT" "$D" --batches stock-controls stock-order --stock-replica tails
python -m "$P.stock_fine" "$OUT/stock-fine" "$OUT/spheres/meshes"
python -m "$P.stock_fine_report" "$OUT" "$D"
python -m "$P.window_sweep" "$OUT/windows-cpu" "$OUT/spheres/meshes" --factor 2
python -m "$P.window_sweep" "$OUT/windows-smoke" "$OUT/spheres/meshes" --factor 2 --gpu 0
python -m "$P.window_sweep" "$OUT/windows-gpu" "$OUT/spheres/meshes" --factor 256 --gpu 0
python -m "$P.window_report" "$OUT" "$D" --references spheres-gpu longer tails --checks windows-cpu windows-smoke --long windows-gpu
```

The two coarse boxes have half-widths of three and five 5 mm cells,
in a 64³ vacuum host. The incident wave travels along (1,0,0), (1,1,0)
or (1,1,1). The polarizations ψ = 0° and 90° are orthogonal.
TF/SF and NTFF half-widths are 11 and 15 and the PML has eight layers.
The coarse record lasts 3.2 ns. The source is a 7.5 GHz Ricker pulse.
The stock controls use a 48³ host, 2.5 mm spacing, eight-cell DG
half-width, a 3.5 GHz pulse, 1.6 ns record and six PML layers.
Translation moves only the DG box, including every vertex of its mesh.

`scattering` stores the unrounded complex far fields, 150 probe phasors,
incident spectrum, orientation, quadrature weights and power validation
mask. Total scattering is the integral of bistatic cross section divided
by 4π using a 12 × 24 Gauss–Legendre and azimuth grid. A separate
18 × 36 grid checks angular integration. Compare the raw sphere against
Mie on two principal cuts with 61 angles each. The empty controls use
the same illumination and outer dimensions. Their interior mesh has
no PEC hole. In a pair the mesh is read from a single pickle-free NPZ.
If a pilot is requested, the Whitney pilot must produce an accepted new
mesh before the matched solve can start.

The report checks HDF5 vertex coordinates, connectivity, element groups
and clock against the actual paired input. The optional CUDA replica
must reproduce the CPU case list exactly. The comparison uses relative
L2 errors of the incident vectors, complex probe arrays and far fields.
The uniform reference scatters almost no power. Its far-field difference
is normalized by the incident field norm times the host spacing. With
the replica, all comparisons between record lengths use CUDA on the same
frozen meshes. The pattern-change column divides the norm of the change
in linear RCS by the norm of Mie on the two cuts. The integrated-change
column is the fractional change in total cross section.

The change in the stock result on doubling the record motivated a
separate duration study. Double each observation window through 51.2 ns,
keeping the original DFT frequencies and rectangular acquisition. The
duration report checks the 450 receiver channels against the longest
window sample by sample. It compares the norm of each successive change
of the two cuts with the norm of the Mie pattern at the same frequency.
Use non-overlapping blocks of approximately 0.4 ns to summarize the
mean squared electric field. A Hann window applied to the second half
of each time series estimates the frequency with the largest sum of
periodograms across the channels.

The `factorial` subprocess can replace just the masses, exchange scale or
edge treatment. Its dummy control exercises the new setup with Whitney
masses and full exchange. The HDF5 fields, effective rows, rate bounds,
dual volumes and comparison against unmodified Whitney are checked on
readback. `--variants` with an empty list runs just the public pair.
The order comparison uses identical vertices and connectivity.
An optional `--cpu-pilot face-controls` in the control report compares
the initial face-diagonal CPU run against the complete P2 GPU matrix.
It excludes the initial face-interior control whose mask was subsequently
corrected to respect reflection symmetry.

The sphere operator check takes the saved axial mesh for each of the
stock, coarse P2, coarse P3 and pilot-refined pairs, including the
empty controls. It reconstructs the clock, exchange cap and full mass
arrays and checks each against its own HDF5 file. The lossless test uses
the original 48³ or 64³ grid and closes its exterior with PEC walls.
The resulting bounds apply to the coupled lossless update. They omit
the PML terms. The separate scattering tests vary the PML thickness.

The stock factorial repeats the axial sphere and empty enclosure for
12.8 ns. For the late spectrum, take each receiver channel from 3.2 ns
to the end, apply a Hann window, and normalize the transform by the
sum of the window weights. Divide the Euclidean norm of the complex
channel amplitudes by the largest norm of the electric field array in
the first 3.2 ns. Eightfold zero padding interpolates the curve. The
separate 4 GHz complex samples use exact frequencies and the simulation
time origin. Neither taper changes the Mie comparison. The stock
replica check compares the two public profiles on CPU and CUDA with
the same 12.8 ns acquisition and P2 operators.

The `stock_fine` diagnostic observes every P2 electric degree of freedom
immediately after each fine electric shear. It also retains the raw
histories of 48 DG components and 48 shared edges. Using the host step
T, the substep count n and a 4 GHz carrier, accumulate a complex DFT
for each fine phase j = 1,…,n. Apply one common Hann taper to the host
blocks from 3.2 ns to 12.8 ns. A normalized FFT over j, with a one-sample
phase shift, gives coefficients at 4 GHz + q/T. Their sum recovers
the host-tick coefficient. The diagnostic independently transforms all
96 raw histories at the same signed frequencies. Confirm that observing
the finer clock leaves the full host receiver and far-field arrays
identical to the original controls. The DG volume measure integrates
the squared electric amplitude with the tetrahedral mass matrix. The
edge measure averages the squared amplitude over all shared edges.
These are field norms. The planar transmitted power uses a distinct
flux calculation.

The per-element study uses the same mass integral on each tetrahedron.
For the q = −1 and q = 0 terms, `stock_cells.npz` gives unnormalized
squared field integrals, and the corresponding mesh cell centers and
volumes. The outer group contains elements whose center is within one
host spacing of any of the six DG faces. For normalized shares sᵢ and
tetrahedral volumes Vᵢ the effective volume is 1 / Σ(sᵢ² / Vᵢ).
The boundary plots show the integral in the tetrahedron adjacent to
each triangle. The coordinate origin is the lower DG corner.

The additional `window_sweep` runs to 409.6 ns on the stock geometry.
A rectangular DFT uses the same pointwise multipliers at all record
lengths. After complete E and H samples, the script copies the six
accumulators and incident transform. It finalizes the copies and queries
the compiled far-field request for all directions. The live observer
keeps accumulating. The ordinary HDF5 file provides a separate check at
the last step. The report compares receiver histories, complex far
fields, cross sections and incident fields at every independently
available cutoff from 1.6 through 51.2 ns. Do not use this procedure
with a taper that depends on the full duration.

For the four longest doubled windows, average the complex NTFF and
incident transforms over the saved cutoffs in the last half of each
record, then form the cross section. This keeps early samples at full
weight and applies a decreasing staircase to the tail. Compare with the
ordinary rectangular acquisition. Use the same linear Mie norm for
the change between lengths. The original acquisition remains the
primary measurement.

In the full 409.6 ns record, evaluate the receiver spectrum from
3.2 ns with a Hann window, fourfold padding and the same early
normalization as above. To check the phase motion independently,
take successive complex differences of the 4 GHz NTFF accumulations
over the three final doublings. Each group contains eight approximately
equal intervals. Divide each difference by its elapsed time. Fit a
single complex multiplier z from each increment to the next across all
directions and polarizations by least squares. Report arg(z) divided
by 2π times the interval as an effective offset, with the residual.
Multiple modes can give a poor fit.

A saved mesh bank can be supplied to `scatter_batch` and `cost` with
`--mesh-bank`. Replaying an accepted pilot mesh this way skips the pilot
but preserves the subsequent operator. The batch manifest records every
child command, job label, backend, input hashes, completion and failures.
The four field-data files per run are `run.h5`, `incident.npy`,
`fields.npz` and `result.json`.

### Stock sphere at shorter DG steps

Use the P2 axial geometry, pulse and 12.8 ns window from `stock_fine`.
Hold the host step at full Courant. The public matched profile must
recompute the rows and filter from each realized DG step. Compare
both public profiles with the same saved sphere and empty meshes.

```bash
for dg in 0.75 0.64 0.54 0.36
do
  python -m "$P.stock_fine" "$OUT/stock-fine-$dg" "$OUT/spheres/meshes" \
    --dg-courant "$dg" --variants --probe-elements 1980 886 1983 1997 1417
done
python -m "$P.stock_clock" "$OUT" "$D"
```

The stock P2 sphere with DG Courant factor 0.75 uses 18 fine steps.
The smaller factors should give 20, 24 and 36. A candidate for the late
4 GHz response is a fast DG oscillation whose signed frequency is
4 GHz minus the host sampling rate. As a diagnostic, keep its inferred
continuous-time frequency fixed and change the discrete Verlet step.
For host sampling frequency F, fine counts n₀, n and host bin f₀, use

```text
u = n₀ sin(π (F − f₀) / (n₀ F))
f = F − n F arcsin(u / n) / π
```

With f₀ = 4 GHz and n₀ = 18 the predicted folded frequencies are
4.191, 4.438 and 4.747 GHz. This ignores the host coupling, which
can change the actual modes. For a direct check, find the largest
late component over the same 3.7–5.2 GHz interval for all four clocks.
Compare the fine samples at F − f with the exterior receiver spectrum
at f. Report the entire measured curve and keep all seven Mie bins.
The clock study is separate from the original design and came after
the first two fine histories had been inspected.

The five tetrahedra with the highest integrated squared electric field
in the q = −1 bin on the original matched P2 sphere have zero-based
indices 1980, 886, 1983, 1997 and 1417 in the persisted mesh. None of
the original 16 random elements lies in this set. Keep the original
random channels, add every electric degree of freedom of these five
elements on all PEC reruns, and compute a separate spectrum weighted
by the five tetrahedral mass matrices. Include a repeat of the original
clock to check exact agreement with the first measurement. Use the same
3.7–5.2 GHz interval for all peaks. The added probes were selected after
seeing the original spatial distribution, before changing the clock.
The empty mesh has different connectivity and uses only its random probes.

### Separating fast dynamics and the host impulse

Use the full set of phase transforms from the stock runs. The following
checks only rebuild the geometry and apply the original curl operators.
They work on the CPU and use the exact meshes and clocks from HDF5.

```bash
python -m "$P.stock_balance" "$OUT" "$OUT/operators/balance" "$D" --clocks
BANK="$OUT/operators/modes"
python -m "$P.stock_modes" "$OUT" "$BANK" --control combined
for dg in 0.75 0.64 0.54 0.36
do
  python -m "$P.stock_modes" "$OUT" "$BANK" --dg-courant "$dg"
done
python -m "$P.stock_modes" "$OUT" "$BANK" --report "$OUT/operators/modes-check" "$D"
```

Let T be the dimensional host time step, h = T/n and x the electric
samples on the tetrahedra and shared edges. The isolated fast block
contains the DG and shared magnetic degrees of freedom. Let F be its
Faraday map and G its return, including the Whitney drive, feedback and
tangential curl. The electric stiffness K = −T² G F is self-adjoint
in electric mass. Two successive shears eliminate the half-step H.

```text
n² (x[j+1] − 2 x[j] + x[j−1]) + K x[j] = 0
```

At the midpoint of the host period there is an extra source. The
unfiltered magnetic impulse acts only on the Yee samples there, so
its electric image z is supported on shared edges. Put
a = exchange_filter_s2 / T². Applying G to the filtered impulse gives
(I − a K)z. This follows by distributing G over the two correction
terms, including the magnetic lift into the DG volume. The edge block
alone determines z in these runs. Solving that system leaves the
volume portion for an independent test.

At frequency f + q/T the second difference contributes
−d_q = −4n² sin²(π(f T + q)/n). Transform the residual (K − d_q I)X_q
back to the n phases. Only the host midpoint and phases 1 and n
can remain. The latter two cross between different Hann weights.
In the q = −1 bin the midpoint has a minus sign, which is included in
z. Report each contribution in the electric mass norm divided by
d₋₁ ‖X₋₁‖. The two contributions are complex vectors. Their norms
need not add to the norm of the residual.

The mode extraction is a follow-up to the observed concentration near
4 GHz. It uses the mass factors W with WᵀW equal to the electric mass
and applies W K W⁻¹. Use the dominant real phase of the original
matched q = −1 field as a common starting vector. Select two distinct
Ritz values in the interval 36–39 with the largest starting overlaps.
At half and full Lanczos length, minimize the projected residual
including the last truncated coupling. Orthogonalize the two full
vectors, diagonalize this two-dimensional restriction and measure
the residual with the original operator. The default length of 12,288
uses about 6.5 GB for the basis on the original P2 sphere. The raw
search omits reorthogonalization, so only checked, orthogonal vectors
are used. The search is targeted and cannot count all modes.

For each eigenvalue λ, the corresponding positive frequency is
n arcsin(√λ/(2n)) / (π T). The folded frequency is 1/T minus that
value. An isolated eigenmode receives the factor 1 − a λ on the
electric image of the impulse. Check this factor again against the
measured filtered and recovered unfiltered projections. The fixed
rows share K at both exchange scales. The public profile recomputes K
for each clock. The modes are defined without the host impulse, so
their frequencies need not coincide with peaks of the coupled system.

### Testing the two shapes at the moving peak

After `stock_clock` and `stock_modes`, run

```bash
python -m "$P.stock_moving_modes" "$OUT" "$D"
```

Keep the two matched eigenvectors at 18 steps as a fixed basis. For
each of the four clocks, evaluate the recorded fine fields of both
profiles at 4 GHz and at the local matched spectral maximum, in the
q = −1 bin. Use the same 3.2–12.8 ns Hann window. Compare the direct
4 GHz transforms against the phase accumulations.

Estimate two complex amplitudes by least squares on tetrahedra 1980
and 886, where the two modes peak. Use the electric mass norm. Apply
the same two amplitudes without modification to tetrahedra 1983, 1997
and 1417. Also map the predicted volume and shared-edge samples out
of mass coordinates for a comparison on the original 96 random
channels. These last two errors use the unweighted field norm. The
common square root of the vacuum permittivity cancels. Report the
relative residual on each set and separately the squared projection
onto the two-dimensional subspace using all five local elements.

This is a spatial diagnostic on a selected set of elements. They were
chosen after seeing the original 18-step spatial distribution. The
random channels were chosen before the mode analysis.

### Dense frequency check of the moving sphere response

The 20-step matched peak moved between two of the stock bins. This
follow-up was designed after the 18- and 20-step spectra. Keep the
paired 12.8 ns axial P2 runs, all source and receiver settings, the
four DG Courant factors, both public profiles and both frozen meshes.
Evaluate the seven original bins and the same 51-point grid from
3.75 through 5 GHz at 25 MHz spacing in every acquisition. This gives
55 unique frequencies. A denser evaluation of a finite-time DFT does
not improve the independent 78.125 MHz frequency spacing.

Use the ordinary angular RMS norm on both cuts at each frequency.
Compare the seven original points, the complete 3.75–5 GHz grid,
the worst sample on that grid and the sample closest to the strongest
matched folded peak measured independently on the fine clock. Retain
both profiles at all frequencies, integrated cross sections and the
empty controls. Keep this diagnostic separate from the main stock
benchmark and from clock-dependent changes to the source or mesh.

```bash
for dg in 0.75 0.64 0.54 0.36
do
  python -m "$P.stock_band" "$OUT/stock-band-$dg" "$OUT/spheres/meshes" --dg-courant "$dg"
done
python -m "$P.stock_band_report" "$OUT" "$D"
```

Run `stock_clock` first. The dense report compares complex incident
and far fields against `stock-fine-$dg` at every overlapping frequency.
It also checks the receivers throughout the record, the HDF5 clocks,
both meshes and the resolved profile before calculating the denser
curves.

### Blocking exchange with the selected pair

This diagnostic tests whether those modes influence the exterior error.
It works in an isolated OpenMP process on the P2 stock PEC mesh. Use
the modes for each clock, including the recomputed electric and magnetic
masses. The operator and the projection targets depend on the object.
There is no corresponding matched pair on the empty mesh.

Let Eⱼ be an electric eigenvector with unit electric mass norm and
eigenvalue λⱼ of K. Its magnetic partner is Hⱼ = T F Eⱼ / √λⱼ. The
fast magnetic mass M includes the volume and shared Yee fields. Verify
the residuals with the live curls and check that Hᵀ M H is the identity
for the two columns of H. Apply a Cholesky correction for roundoff.
For the selected diagonal mask D, define Q = I − H D Hᵀ M.

Write A for the filtered injection of a slow magnetic impulse into the
fast state. Replace the injection with Q A and its mass-adjoint readout
with A* Q. Only the two vector corrections are evaluated by the new
driver. The existing slow impulse, its filter and the original readout
are still calculated by the ordinary runtime. Check the two projections
with eight independently generated boundary vectors. A separate unit
test uses a dense, noncommuting example and a nonzero initial state to
check both halves of a step. The intervention changes exchange only.
It never projects the accumulated state or changes the fast integrator.

```bash
python -m "$P.stock_isolation" "$OUT/isolation-0.75" "$OUT" --dg-courant 0.75 --block sham both first second
for dg in 0.64 0.54 0.36
do
  python -m "$P.stock_isolation" "$OUT/isolation-$dg" "$OUT" --dg-courant "$dg" --block both
done
python -m "$P.stock_isolation_report" "$OUT" "$D"
python -m "$P.stock_block_windows" "$OUT/mode-windows" "$OUT" --factor 128
python -m "$P.stock_block_report" "$OUT" "$D"
```

Use the same 55 frequencies and 12.8 ns as the dense-band check. The
sham uses a zero mask. Compare every receiver sample and every complex
far-field and incident bin with the public run. Record both unblocked
input coefficients per half step and both magnetic coordinates at
each readout. For the exterior amplitude ratio, transform all 450
channels at the original matched receiver peak using the late Hann
window. Use the norm of the complex channel vector. For the longer
record repeat the n = 18 two-mode intervention with the seven original
bins. Compare every available window to the stock sphere study and
verify the overlap at 12.8 ns. The HDF5 attribute
`dgtd.experimental_mode_block` distinguishes each test from ordinary
runs using the same `interface_matching` profile.

### Coverage between the original stock frequencies

Use the same 25 MHz spacing across 2–5 GHz. This follow-up tests
whether peaks between the seven reference bins change the conclusions
for the individual controls or P3. It uses all 121 points on each
record and both frozen meshes at the stock DG Courant factor. Run
`stock_band` and the two stock factorial batches before the report.

```bash
for order in 2 3
do
  for target in pec ghost
  do
    python -m "$P.stock_range" "$OUT/stock-range-p$order-$target" "$OUT/spheres/meshes" \
      --target "$target" --order "$order"
  done
done
python -m "$P.stock_range_report" "$OUT" "$D"
```

Check all 14 histories against the earlier 7-bin controls and all
four public P2 profiles and targets against the 55-bin records. At
each order compare with Whitney on the same grid. The summary reports
the same two-cut linear error norm, equal-weight RMS over frequency,
the worst frequency, gain in percentage points, and the median gain
in the integrated empty-box cross section. The zero change in each
Whitney row is by definition. The number of improved samples counts
correlated frequencies on the same acquisition.

### Original rows and exchange over time

After inspecting the 121-point sample, repeat the 2 × 2 comparison
on the same P2 PEC mesh at 204.8 ns. Keep the 26 cutoffs and seven
original frequencies. Run `stock-controls` and `windows-gpu` first.
The four fixed combinations use Whitney or the reference rows with
the original exchange or 1/16 scale. A fifth curve uses the public
clock correction from the pre-existing 409.6 ns run.

```bash
python -m "$P.stock_factor_windows" "$OUT/factor-windows" "$OUT/spheres/meshes" --factor 128 --gpu 0
python -m "$P.stock_factor_report" "$OUT" "$D"
```

Compare resolved weights and filter strengths to the original CPU
controls. Cross-check the 450 receiver histories over the first 12.8 ns
and every overlapping far-field bin. The repeated Whitney case checks
all 26 cutoffs against the longer CUDA run. Only the public profiles
have the 409.6 ns endpoint. The long factorial concerns the sphere,
at seven frequencies. Keep the denser 12.8 ns sample separate.

To run the shorter CPU check, use the same first command with
`"$OUT/factor-pilot"` as output, `--factor 2` and no GPU. Run the
second command with `--pilot` and a separate output folder after
the short `windows-cpu` run.

### Longer coarse records at two PML thicknesses

Keep the 5 mm host, direction, polarization, sphere mesh, empty mesh,
time steps, source, NTFF surface and angular grid fixed. Repeat for
eight and twelve PML cells. Leave the physical grid size fixed. Each
batch contains the two illuminations, sphere and empty control, and
both interface profiles.

```bash
for width in 8 12
do
  python -m "$P.window_sweep" "$OUT/windows-coarse$width" "$OUT/spheres/meshes" \
    --coarse-pml "$width" --factor 128 --gpu 0
done
python -m "$P.coarse_windows" "$OUT" "$D" --references spheres-gpu longer tails
```

Each 409.6 ns run gives 26 acquisition lengths. To split a batch
use `--direction axial` and `--direction face` in separate output
directories. Pass their names to `coarse_windows --batches` in the
order 8 axial, 8 face, 12 axial, 12 face.

The analysis reopens the ordinary HDF5 data and checks each saved
cutoff with an independent acquisition where available. There are
40 comparisons for eight cells and 16 for twelve cells. The reference
length is 3.2 ns. Compare the linear angular cross sections at each
frequency using the norm of the two Mie cuts as a common denominator.
Keep the PML change, doubling the duration and absolute Mie error
separate. The empty controls use the same full-sphere quadrature as
the primary study. On this server use `spheres-gpu-v2` in place of
`spheres-gpu` in the command above.

For a further duration check, the 128-factor report compares complex
field averages for the nine rectangular cutoffs from 102.4 to 204.8 ns
and from 204.8 to 409.6 ns. Both intervals include their endpoints.
Average incident and scattered amplitudes separately, then calculate
the linear cross section. This is a staircase taper on the late part
of each pulse. It measures sensitivity to abrupt truncation. The
primary comparison still uses each complete rectangular record.

### Linear error across the full sphere

Keep the two principal cuts as the benchmark. To check sensitivity to
angular sampling, repeat both coarse PEC orders, three directions and
two polarizations with 24 × 48 and 36 × 72 directions. Also repeat the
short stock P2 case. Only the integration grid changes. Use the same
frozen sphere meshes and retain both cuts on every run.

```bash
for order in 2 3
do
  python -m "$P.angular_sweep" "$OUT/angles-p$order" "$OUT/spheres/meshes" \
    --order "$order" --gpu 0
done
python -m "$P.solid_angle" "$OUT" "$D" --coarse windows-coarse8 windows-coarse12
```

Omit `--coarse` for the four split directories used on this server.
The full report also reads the stock and coarse prefix batches,
extended stock frequency samples, controls, mode-isolation experiments
and refined cases. For a preliminary check use `--base-only` in a
separate directory before running the additional batches.

Let s be the incident direction, e the incident electric polarization
and d the observation direction. Reconstruct the PEC Mie amplitudes
at μ = s·d. The intensity fraction parallel to the scattering plane
is (e·d)² divided by (e·d)² + ((s × e)·d)². Mix the two squared
amplitudes with this fraction and its complement. In either collinear
direction the two intensities agree.

The independent reference computes the regular radial function x jₙ(x)
by a power series with leading term xⁿ⁺¹/(2n+1)!! and successive ratio
−x²/[2m(2n+2m+1)], m ≥ 1. Use the upward recurrence for x yₙ(x),
polynomial derivatives for πₙ = P′ₙ and τₙ = μ P′ₙ − (1−μ²) P″ₙ,
and 32 terms in extended precision on this host. Check the change
after term 16, both collinear limits, the optical theorem and the
total cross section from a separate 64-point angular integral.
Compare the reconstructed reference with the saved two cuts.

For each frequency divide the weighted L2 norm of the difference in
linear cross section by the same norm of Mie. Use the recorded
Gauss–Legendre and equal-azimuth weights once in each squared norm.
Exclude the 122 cut directions from the integral. Give each frequency
equal weight in the band RMS. `solid_angle_convergence.csv` compares all
three grid sizes and the coarse comparison plot uses the finest grid. The per-frequency and summary files include the
quadrature size explicitly for each run.

## Verification and reuse

After a complete run the archive tool makes a compact mesh bank, records
the batch commands, checks raw files against the original measurement
hashes, indexes the evidence and copies the source files
into `$OUT/solver-freeze/final.tar`. For an uninterrupted run use

```bash
python -m "$P.archive" "$D" --root "$OUT" --meshes boxes spheres refined cost-gpu --check-sources --check-raw "$OUT"
python -m "$P.archive" "$D" --check-sources --check-raw "$OUT"
```

Omit `--check-raw` and its path to check the portable files alone.
`--check-sources` also checks the current source files. The base revision
and the source hashes together identify the solver used for the study. Use
`--interrupted` only when indexing a stopped batch whose results were
replaced or independently verified. Use `--stopped` for batches manually
stopped without a replacement. The index keeps the failed count and
lists the missing jobs. The [server log](../../../runs/dgtd_interface_validation/VALIDATION.md)
lists each interrupted run, its replacement and the exact join options.

The CUDA environment in the command table records the original visible
device. Use the logical device number in each command after selecting
an appropriate GPU. Some source snapshots predate the expanded stencil
checks, symmetric face-interior control or memory preflight. The archived
per-batch hashes distinguish them. The public dual-volume weights stayed
unchanged through those checks.
