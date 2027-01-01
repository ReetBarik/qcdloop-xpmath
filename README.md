# QCDLoop + xpmath: reproducibility artifact

Scripts, vendored source, and curated results for a case study of
[xpmath-kokkos](https://github.com/ReetBarik/xpmath-kokkos) applied to the Kokkos
port of [QCDLoop](https://github.com/ReetBarik/qcdloop-kokkos).

This repository is the QCDLoop counterpart of
[Omega-xpmath](https://github.com/ReetBarik/Omega-xpmath). QCDLoop is the
extra-precision library case: the box integral is evaluated in `ff`, `tf`, `qf`,
and `dd`, each in a strict and a fast tier. Storage of the published
coefficients is the backend type; the accuracy reference is FP128
(`Box_true.txt`).

## Status

Source is vendored from local `xpmath_enabled` tip
`00c7cac784ac7964e820ca7971c733d9fc561c52` (see `pins.env`). That tip is two
commits ahead of `origin/xpmath_enabled`.

CPU coeff1-real histogram results are in `results/CPU/accuracy/` and
`figures/CPU/`. GPU 12.8M kernel-time tables are in `results/B300/timing/`
and `results/B200/timing/`. The ratio figure is
`figures/GPU/box_kernel_time_ratios.png`. The FP-skew study tables are in
`results/CPU/timing/`, `results/B300/peak/`, `results/B200/peak/`, and
`results/fp_skew_gap/`. Raw 100k CSVs stay outside git. `Box_true.txt`
stays outside git. GPU accuracy results are not in this commit.

## Layout

```
qcdloop/     vendored qcdloop-kokkos at the pinned SHA
analysis/    plotting and digit-audit scripts
scripts/     build and run helpers
pins.env     QCDLoop SHA, xpmath commit, Kokkos version
results/     curated measurement outputs
figures/     plots regenerated from results/
```

## Reproduce the CPU histogram

```bash
cp config.sh.example config.sh && $EDITOR config.sh

# Rebuild the committed figure from the curated histogram table:
python3 analysis/plot_coeff1_real_histograms.py plot

# Optional full rerun, after installing Kokkos 5.1 and xpmath-kokkos v0.4.0:
scripts/build_cpu.sh
scripts/run_cpu_accuracy.sh
python3 analysis/plot_coeff1_real_histograms.py score \
  --csv-dir "$WORK/cpu_accuracy_100k" \
  --true "$BOX_TRUE"
```

Binaries and raw CSVs land under `$WORK`.

## Reproduce the GPU timing figure

```bash
# Rebuild the committed figure from the curated 12.8M tables:
python3 analysis/plot_gpu_timing_ratios.py
```

A full GPU rerun needs a B300 or B200 node you already hold. The scripts do
not ssh or submit jobs.

```bash
# On a B300 node:
scripts/build_b300.sh
scripts/run_b300_timing.sh

# On a B200 node:
scripts/build_b200.sh
scripts/run_b200_timing.sh
```

JLSE `nvidia-smi` currently reports the B300 GPU as `NVIDIA GB300`. The B300
scripts accept that name and require compute capability 10.3.

## Reproduce the FP-skew comparison

```bash
python3 analysis/analyze_fp_skew_gap.py
```

This rebuilds `results/fp_skew_gap/` from the curated CPU mode-0 table,
12.8M GPU tables, achieved peak ratios, cuobjdump summary, and compact
Nsight summary. A full rerun uses:

```bash
scripts/run_cpu_timing_mode0.sh
scripts/run_cuobjdump_gpu_binaries.sh
# On a B300 or B200 node you already hold:
GPU=B300 scripts/run_fp_peak_bench.sh
GPU=B300 scripts/run_ncu_box_direct.sh
```

Nsight reports, cuobjdump SASS dumps, and campaign logs stay under `$WORK`.
