# Three-row Yee–DGTD interface matching

**Keep Whitney as the default.** The three-row profile substantially
reduces single-interface reflection at full Courant. It can increase
reflection at shorter steps, increase scattering error on a closed box,
and change the divergence of the physical magnetic flux in the corrected
cells. Use `SubGridDGTD(..., interface_matching="three-row")` for controlled
experiments with cubic cells, a homogeneous lossless exterior and
uniform Verlet. The default remains `"none"`.

[Detailed measurements](EVIDENCE.md) · [Commands](../../testing/dgtd/interface_matching/README.md) ·
[Environment and run log](VALIDATION.md) · [User guide](../../docs/source/DGTD_subgrid.rst)

**Run status on 16 December 2026.** The planned planar
comparisons and long cavities finished. Two supplementary empty controls
and the last five CUDA checks were unfinished. See [stop status](VALIDATION.md#stop-status).

## Data

* The [planar spectra](planar_spectra.npz) contain the original arrays
  for 248 planned cases and two stress cases. With NumPy, open the file
  with `allow_pickle=False` and use keys such as `Y005/half-space_Combined_R`.
  Reflection matrices use TM then TE for both polarizations.
* The [cavity energy traces](cavity_energy.csv.gz) retain the recorded
  samples for every row of [cavities.csv](cavities.csv). Group by
  `batch` and `run` to recover individual time series.
* The [coarse sphere and empty controls](coarse_recorded.csv) cover
  14 completed runs at 26 cutoffs and three frequencies. Use each
  `run` as a prefix in the [field arrays](coarse_recorded.npz), for
  example `run + "/far"`. The first 122 directions cover two 61-point
  cuts at `angle_deg`. The remaining directions use the quadrature weights.
* See the [frozen meshes](meshes/), [batch index](batches.csv) and
  [verification instructions](VALIDATION.md#verify-the-published-data).

## Oblique reflection

All 248 [planned rows](../dgtd_interface_matching/planned_planar_cases.csv)
were valid for TE and TM, with two additional stress cases. The
coefficients were frozen before evaluation. Gain is Whitney minus matched
total reflected power in dB, including cross polarization. The table
counts normal incidence once per resolution.

| Paired comparisons | Improved / planned | Median gain | Worst gain |
|---|---:|---:|---:|
| Full Courant, P3/r4, 0–75° | 273 / 273 | 17.80 dB | 0.063 dB |
| Held-out directions | 64 / 64 | 10.41 dB | 0.554 dB |
| Grazing, propagating | 54 / 54 | 1.02 dB | 0.004 dB |
| Grazing, below cutoff | 5 / 18 | −0.027 dB | −0.158 dB |
| Reduced Courant, clock correction | 32 / 36 | 6.87 dB | −25.66 dB |
| Changed order or mesh density | 48 / 48 | 8.27 dB | 0.301 dB |

![TE and TM reflection versus incidence angle for 10, 8 and 6 host cells per wavelength](reflection.png)

**Y005** at 45° TE and six cells per wavelength reproduces the
−28.11 → −46.53 dB result. **Y219** is the largest planned regression.
At half Courant, 55° TM and 45° azimuth, the return increases from
−63.65 to −38.00 dB. [Compiled time-domain checks](native_strip.csv)
on all six faces reproduce a 25.64 dB loss. An additional angle scan found a 29.80 dB loss
at 55.5°. Refining the mesh or mixing TE and TM can also reverse a gain.
The independent two-period check agrees with the half-space reflection
amplitudes within 1.12 × 10⁻¹¹ over all 250 cases.

[Reflection PDF](reflection.pdf) · [Per-polarization results](robustness.csv) ·
[Complex amplitudes](planar.csv.gz) · [Mechanism](mechanism.pdf) ·
[Y005 pulse](pulse.pdf) · [Y219 pulse](Y219/pulse.pdf) ·
[Measurement checks](pulse_limits.pdf) · [Mesh study](mesh.pdf)

## Closed boxes

* [All 14 full-Courant cavity runs](stability.pdf) reached 500,000
  steps. The largest modified-energy drift was 2.32 × 10⁻¹⁴. Against
  [uniform Yee](vacuum_reference.pdf), the small vacuum box's receiver
  error over the first 2 ns rose from 1.08% to 1.72%.
* [Empty enclosure](empty_box.pdf) leakage fell in 60/72 main
  comparisons. The worst loss was 1.21 dB.
* [Coarse PEC sphere](sphere.pdf) angular RMS error across three
  frequencies fell from 28.47% to 15.54% axially and rose from 12.77%
  to 15.79% for face-diagonal illumination at ψ = 90°. The signs survived
  all 26 [record lengths](EVIDENCE.md#coarse-sphere-through-4096-ns) through 409.6 ns,
  thicker PML and pilot refinement.
* [Stock sphere](record_length.pdf) error fell from 3.67% to 3.21%
  over 1.6 ns. The other 33 [acquisition lengths](stock_windows.pdf)
  favor Whitney. At 409.6 ns the errors are 3.77% and 12.73%,
  respectively. The pattern is still changing at the final doubling.
  On the [fine clock](stock_fine.pdf) a strong component at −203.7 GHz
  aliases to 4 GHz. [Five tetrahedra](stock_localization.pdf) near the
  DG boundary contain 84% of its squared electric field. With the
  spatial rows fixed, reducing the filter coefficient increases
  the impulse retained by [two localized modes](EVIDENCE.md#two-localized-fast-modes)
  from 4.65% to 94.04%.
  Increasing the fine steps from 18 to 36 [moves the peak](stock_clock.pdf)
  from 4.0 to about 4.72 GHz. On a [common frequency grid](stock_band.pdf)
  the worst matched angular error grows from 21.40% to 28.04%.
  [Blocking exchange with both modes](stock_isolation.pdf) brings
  the errors at those two frequencies down to 1.96% and 1.79%.
  With both modes blocked, the 4 GHz error stays below 2.1% through
  [204.8 ns](stock_block_windows.pdf). This diagnostic depends on
  the exact mesh and object.
  At 12.8 ns over [121 frequencies from 2 to 5 GHz](stock_range.pdf),
  matching raises the P2 band error from 3.59% to 4.82%. P3 improves
  from 3.70% to 2.93%.
* [Magnetic divergence](flux_regions.pdf) in vacuum reached 0.587
  in the 24 cells touching the small box faces and 0.0587 over the
  entire exterior. These normalized values use synchronized fields.
  The storage-weighted divergence stayed near roundoff.
* [Step time](cost.pdf) changed by less than 1% in the median over
  five paired repeats per configuration on CPU and CUDA. Memory increases
  by one additional copy of the full Yee material index array.

Any revision should address the shorter-step losses and late fields
near the box boundary. Keep these coefficients and negative cases
as a fixed comparison.
