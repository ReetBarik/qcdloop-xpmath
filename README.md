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
`figures/CPU/`. Raw 100k CSVs stay outside git. `Box_true.txt` stays outside
git. GPU results are not in this commit.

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

Binaries and raw CSVs land under `$WORK`. GPU builds (GB300, B200) are not
wired yet.
