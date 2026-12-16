# Reproducing Stage D

Run in the research checkout with gprMax and the DGTD test dependencies installed. Use an available double-precision CUDA device for the GPU jobs. The sequence below runs serially across studies. The original study overlapped independent runs across CPU workers and three GPUs. Set CUDA_VISIBLE_DEVICES externally if needed. The GPU drivers use visible index 0. The CPU and CUDA suites include existing negative tests of unsupported configurations.

```bash
set -e
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg
OUT=$(mktemp -d "$PWD/runs/dgtd-stage-d-XXXXXXXX")
D=runs/dgtd_stage_d
P=testing.dgtd.interface_matching
python -m pytest -q -m 'not gpu' tests/dgtd/test_interface_matching.py tests/dgtd/test_stage_c.py
python -m "$P.material_sweep" "$OUT/replay" --workers 3
python -m "$P.dielectric_maps" "$OUT/maps" --workers 14
```

For exact comparisons retain the checked-in JSON coefficients. To repeat the optimization independently, run the command below and inspect the resulting seeds and costs. The least-squares solutions can vary with BLAS and SciPy. The isolated runtime adapter reads the archived coefficient files. To use different fits throughout, work in a disposable checkout and replace the archived files before scoring and running boxes.

```bash
python -m "$P.dielectric_fit" "$OUT/maps" "$OUT/refit.json"
for group in scores extra transition; do
  python -m "$P.dielectric_score" "$OUT/maps" "$OUT/$group" "$D/fits.json" "$group"
done
python -m "$P.dielectric_box" "$OUT/boxes" box 6
python -m "$P.dielectric_box" "$OUT/gpu" gpu
python -m "$P.dielectric_box" "$OUT/refine" refine 3
python -m "$P.dielectric_box" "$OUT/matched" matched axis90
```

The electric-only follow-up is a separate fit. It excludes the original fresh directions. The CPU electric boxes reuse all-Yee fields from the sibling boxes directory. The final command regenerates the compact evidence in an output directory that has copies of the two fit files.

```bash
mkdir "$OUT/report"
cp "$D/fits.json" "$OUT/report/"
python -m "$P.dielectric_electric" "$OUT/maps" "$OUT/electric" "$OUT/report"
```

Check that the electric fit matches the runtime JSON before proceeding. To repeat the original electric experiment exactly with the archived values use the frozen mode below in place of the preceding fit command.

```bash
# python -m "$P.dielectric_electric" "$OUT/maps" "$OUT/electric" "$OUT/report" --frozen
python -m "$P.dielectric_box" "$OUT/electric_refine" electric
python -m "$P.dielectric_box" "$OUT/electric_boxes" electric_boxes 4
python -m "$P.dielectric_box" "$OUT/control" control 5
for er in 4 9; do
  for arm in none free fixed; do
    for steps in 5000 50000; do
      for name in random pulse graded; do
        python -m "$P.dielectric_runtime" "$OUT/cavity" "$er" "$arm" "$name" "$steps"
      done
    done
    python -m "$P.dielectric_runtime" "$OUT/cavity" "$er" "$arm" random 500000
  done
  for name in random pulse; do
    python -m "$P.dielectric_runtime" "$OUT/electric_screen" "$er" electric "$name" 5000 --cpu
  done
done
python -m "$P.dielectric_report" "$OUT" "$OUT/report"
python -m pytest -q -m 'not gpu' tests/dgtd
python -m pytest -q -m gpu tests/dgtd
```
