# Analysis scripts

`plot_coeff1_real_histograms.py` rebuilds the CPU coeff1-real histogram from
`results/CPU/accuracy/coeff1_real_histogram.csv`. The `score` subcommand
rescored raw CSVs against `Box_true.txt`.

`plot_gpu_timing_ratios.py` rebuilds the GPU box kernel-time ratio figure from
the curated 12.8M tables:

```bash
python3 analysis/plot_gpu_timing_ratios.py
```

That command reads `results/B300/timing/timing_12800000.csv` and
`results/B200/timing/timing_12800000.csv` and writes
`figures/GPU/box_kernel_time_ratios.png` and
`figures/GPU/box_kernel_time_ratios.pdf`.

The older working-tree scripts in this directory still contain some original
absolute paths. They are not used to rebuild the committed CPU histogram.

Visual language for the earlier boxplots: yellow boxes, red medians, precise
decimal digits on the y-axis, one panel per backend.
