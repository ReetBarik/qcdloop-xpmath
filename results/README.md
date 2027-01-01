# Results

Curated measurement outputs, stored by platform:

- `CPU/` — Kokkos Serial
- `B300/` — NVIDIA B300 (`graceblackwell00/01`)
- `B200/` — NVIDIA B200 (`blackwell00`)

`CPU/accuracy/` holds the coeff1-real digit summary, per-backend metadata, and
the histogram table used to rebuild `figures/CPU/coeff1_real_digit_histograms.png`.

`B300/timing/timing_12800000.csv` and `B200/timing/timing_12800000.csv` are
the curated 12.8M GPU kernel-time tables. Rebuild the ratio figure with:

```bash
python3 analysis/plot_gpu_timing_ratios.py
```

`CPU/timing/timing_mode0_100000.csv` is the Serial mode-0 CPU table used as
the math-overhead proxy. `B300/peak/peak.stdout` and `B200/peak/peak.stdout`
are the achieved FP32/FP64 peak benches. `fp_skew_gap/` holds the compact
cuobjdump and Nsight summaries and the predicted-versus-measured tables.
Rebuild that comparison with:

```bash
python3 analysis/analyze_fp_skew_gap.py
```

Raw 100k CSVs stay under `$WORK`. `Box_true.txt` stays outside git.
Campaign logs, smoke tables, raw driver stdout/stderr, Nsight reports, and
cuobjdump SASS dumps stay outside git.
