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

Raw 100k CSVs stay under `$WORK`. `Box_true.txt` stays outside git.
Campaign logs, smoke tables, and raw driver stdout/stderr stay outside git.
