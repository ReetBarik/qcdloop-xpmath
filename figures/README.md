# Figures

Plots regenerated from `results/` with the scripts in `analysis/`.

```bash
python3 analysis/plot_coeff1_real_histograms.py plot
```

This writes `figures/CPU/coeff1_real_digit_histograms.png` from
`results/CPU/accuracy/coeff1_real_histogram.csv`.

```bash
python3 analysis/plot_gpu_timing_ratios.py
```

This writes `figures/GPU/box_kernel_time_ratios.png` and
`figures/GPU/box_kernel_time_ratios.pdf` from the curated 12.8M GPU timing
tables `results/B300/timing/timing_12800000.csv` and
`results/B200/timing/timing_12800000.csv`. The figure compares B300 and B200.
