# Analysis scripts

`plot_coeff1_real_histograms.py` rebuilds the CPU coeff1-real histogram from
`results/CPU/accuracy/coeff1_real_histogram.csv`. The `score` subcommand
rescored raw CSVs against `Box_true.txt`.

The older working-tree scripts in this directory still contain some original
absolute paths. They are not used to rebuild the committed CPU histogram.

Visual language for the earlier boxplots: yellow boxes, red medians, precise
decimal digits on the y-axis, one panel per backend.
