#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot accuracy of DDFUN Kokkos outputs vs CPU quad-precision baseline.

Compares per-integral Kokkos DD outputs (*_val.txt under result_dd/) against the CPU
quad baseline (Box_true.txt at repo root) using precise decimal digits as the metric.

Layout: 3 rows (Coeff1, Coeff2, Coeff3) x 2 columns (Real, Imaginary).
All subplots share the same x-axis (21 integrals) and y-axis scale.

Usage:
    python3 plot_quad_accuracy.py
    python3 plot_quad_accuracy.py --backend ff --device mi250

xpmath runs (--backend) keep Box_true.txt and each backend's coefficients in
xpmath_accuracy_cache/*.pkl. A later plot loads those pickles. A run with no
--backend still reads the DDFUN text files.

Inputs:
    - Box_true.txt              : CPU quad-precision baseline (all 21 integrals)
    - result_dd/<INTEGRAL>_val.txt : DDFUN Kokkos outputs per integral

Output:
    - ddfun_kokkos_accuracy_plots/ddfun_kokkos_accuracy_all_coeffs.png
"""

import os
import sys
import math
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from collections import defaultdict

# Import csv_parser from the same directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csv_parser import QCDLoopCSVParser


def parse_quad_file_no_header(filepath):
    """
    Parse a quad-precision CSV file that has NO header line.

    The standard parse_box_run_0() skips the first line assuming a header,
    but Box_true.txt and *_val.txt start directly with data.
    """
    parser = QCDLoopCSVParser()
    rows = []

    with open(filepath, 'r', newline='', encoding='utf-8') as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                fields = parser.split_csv_line_with_complex_numbers(line)
                if len(fields) != 8:
                    print("Warning: Skipping line {} in {}: "
                          "Expected 8 columns, got {}".format(line_num, filepath, len(fields)))
                    continue
                parsed_row = parser.parse_row(fields, is_hex_format=False)
                rows.append(parsed_row)
            except Exception as e:
                print("Warning: Error parsing line {} in {}: {}".format(line_num, filepath, e))
                continue

    return rows


# Ordered list of all 21 integrals
ALL_INTEGRALS = [
    'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8',
    'B9', 'B10', 'B11', 'B12', 'B13', 'B14', 'B15', 'B16',
    'BIN0', 'BIN1', 'BIN2', 'BIN3', 'BIN4'
]

# The 6 (coeff, part) combinations for the 3x2 grid
# Rows: Coeff1, Coeff2, Coeff3  |  Columns: Real, Imaginary
COEFF_PARTS = [
    ('coeff1_real', 'coeff1_imag'),
    ('coeff2_real', 'coeff2_imag'),
    ('coeff3_real', 'coeff3_imag'),
]

SUBPLOT_TITLES = [
    ('Coeff1 \u2014 Real', 'Coeff1 \u2014 Imaginary'),
    ('Coeff2 \u2014 Real', 'Coeff2 \u2014 Imaginary'),
    ('Coeff3 \u2014 Real', 'Coeff3 \u2014 Imaginary'),
]

# Repo root: Box_true.txt (CPU quad baseline)
DATA_DIR = '/home/rbarik/qcdloop'

# Default is the original DDFUN run. --backend switches to an xpmath result dir.
VAL_DIR = os.path.join(DATA_DIR, 'result_dd')

# Output directory for this plot (separate from quad_accuracy_plots/)
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'ddfun_kokkos_accuracy_plots')
OUTPUT_BASENAME = 'ddfun_kokkos_accuracy_all_coeffs.png'

# Significand bits. The red median sits on this cap when a point rounds to
# the same double as the quad baseline.
BACKENDS = {
    'dd': {'bits': 106, 'label': 'DoubleDouble'},
    'ff': {'bits': 48, 'label': 'FloatFloat'},
    'qf': {'bits': 96, 'label': 'QuadFloat'},
    'tf': {'bits': 72, 'label': 'TripleFloat'},
    'dp': {'bits': 53, 'label': 'Double'},
}
PLOT_LABEL = 'DDFUN Kokkos vs CPU Quad'
PLOT_TITLE = 'DDFUN Kokkos vs CPU Quad Precision Baseline\nPrecise Decimal Digits'
MAX_PRECISE = 106 * math.log10(2)

# Six coefficient columns, in ParsedRow field order.
COEFF_COLUMNS = (
    'coeff1_real', 'coeff1_imag',
    'coeff2_real', 'coeff2_imag',
    'coeff3_real', 'coeff3_imag',
)
_COLUMN_INDEX = {name: i for i, name in enumerate(COEFF_COLUMNS)}
_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(_HERE, 'xpmath_accuracy_cache')


def _fill_coeff_row(line, dest):
    """Copy the three trailing (real,imag) pairs into dest[0:6].

    Masses and momenta are bracketed, so the only parentheses on a row are
    the three coefficients.
    """
    start = 0
    for col in (0, 2, 4):
        left = line.find('(', start)
        comma = line.find(',', left + 1)
        right = line.find(')', comma + 1)
        if left < 0 or comma < 0 or right < 0:
            return False
        dest[col] = float(line[left + 1:comma])
        dest[col + 1] = float(line[comma + 1:right])
        start = right + 1
    return True


def _read_grouped_coeffs(filepath):
    """Coefficients grouped by integral. Each value is a contiguous (n, 6) array."""
    buffers = {}
    counts = {}
    row = np.empty(6, dtype=np.float64)
    total = 0
    with open(filepath, 'r') as handle:
        for line_num, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            if not _fill_coeff_row(line, row):
                print("Warning: skipping line {} in {}".format(line_num, filepath))
                continue
            comma = line.find(',')
            name = line[:comma] if comma > 0 else ''
            buf = buffers.get(name)
            n = counts.get(name, 0)
            if buf is None:
                buf = np.empty((100000, 6), dtype=np.float64)
                buffers[name] = buf
            elif n == len(buf):
                grown = np.empty((n * 2, 6), dtype=np.float64)
                grown[:n] = buf
                buf = grown
                buffers[name] = buf
            buf[n] = row
            counts[name] = n + 1
            total += 1
    grouped = {}
    for name, buf in buffers.items():
        grouped[name] = buf[:counts[name]].copy()
    return total, grouped


def _cache_is_fresh(cache_path, source_paths):
    if not os.path.exists(cache_path):
        return False
    stamp = os.path.getmtime(cache_path)
    for path in source_paths:
        if os.path.exists(path) and os.path.getmtime(path) > stamp:
            return False
    return True


def _dump_pickle(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.rename(tmp, path)


def load_baseline_coeffs():
    """Box_true.txt coefficients, read from disk only when the pickle is stale."""
    source = os.path.join(DATA_DIR, 'Box_true.txt')
    cache_path = os.path.join(CACHE_DIR, 'baseline.pkl')
    if _cache_is_fresh(cache_path, [source]):
        print("Loading baseline cache: {}".format(cache_path))
        with open(cache_path, 'rb') as handle:
            return pickle.load(handle)

    print("Reading baseline once: {}".format(source))
    total, grouped = _read_grouped_coeffs(source)
    print("  {} rows, {} integrals".format(total, len(grouped)))
    _dump_pickle(cache_path, grouped)
    print("  Wrote {}".format(cache_path))
    return grouped


def _backend_val_dir(device, backend):
    if device:
        return os.path.join(DATA_DIR, 'result_xpmath', device, backend)
    return os.path.join(DATA_DIR, 'result_xpmath', backend)


def load_backend_coeffs(device, backend):
    """One backend's coefficient arrays. Rebuilds the pickle if a val file is newer."""
    val_dir = _backend_val_dir(device, backend)
    tag = '{}_{}'.format(device, backend) if device else 'host_{}'.format(backend)
    cache_path = os.path.join(CACHE_DIR, '{}.pkl'.format(tag))
    sources = [os.path.join(val_dir, '{}_val.txt'.format(name)) for name in ALL_INTEGRALS]
    present = [path for path in sources if os.path.exists(path)]
    if present and _cache_is_fresh(cache_path, present):
        print("Loading {} cache: {}".format(tag, cache_path))
        with open(cache_path, 'rb') as handle:
            return pickle.load(handle)

    print("Reading {} once from {}".format(tag, val_dir))
    grouped = {}
    for integral, path in zip(ALL_INTEGRALS, sources):
        if not os.path.exists(path):
            print("  {}: missing".format(integral))
            grouped[integral] = None
            continue
        _total, one = _read_grouped_coeffs(path)
        grouped[integral] = one.get(integral)
        print("  {}: {} rows".format(integral, 0 if grouped[integral] is None else len(grouped[integral])))
    _dump_pickle(cache_path, grouped)
    print("  Wrote {}".format(cache_path))
    return grouped


def precise_digits_vec(true_value, absolute_error, ref_scale, max_precise):
    """Vector form of calculate_precise_digits. Same branches, same cap."""
    true_value = np.asarray(true_value, dtype=np.float64)
    absolute_error = np.asarray(absolute_error, dtype=np.float64)
    ref_scale = np.asarray(ref_scale, dtype=np.float64)
    abs_true = np.abs(true_value)
    threshold = ref_scale * 1e-30
    with np.errstate(divide='ignore', invalid='ignore'):
        digits = -np.log10(absolute_error / abs_true)
    invalid = ~np.isfinite(true_value) | ~np.isfinite(absolute_error)
    near_zero = (ref_scale > 0) & (abs_true < threshold) & (absolute_error < threshold)
    min_error = abs_true * 10.0 ** (-max_precise)
    return np.select(
        [
            invalid,
            near_zero,
            absolute_error > abs_true,
            (true_value == 0) & (absolute_error == 0),
            absolute_error == 0,
            true_value == 0,
            absolute_error < min_error,
        ],
        [0.0, max_precise, 0.0, max_precise, max_precise, 0.0, max_precise],
        default=digits,
    )


def coeff_digits(baseline_rows, val_rows, field_name, max_precise):
    """Precise digits for one coefficient part. Rows are (n, 6) arrays."""
    n = min(len(baseline_rows), len(val_rows))
    if len(baseline_rows) != len(val_rows):
        print("  Warning: row count mismatch (baseline={}, val={}). "
              "Using first {} rows.".format(len(baseline_rows), len(val_rows), n))
    column = _COLUMN_INDEX[field_name]
    coeff = field_name.rsplit('_', 1)[0]
    real_col = _COLUMN_INDEX[coeff + '_real']
    imag_col = _COLUMN_INDEX[coeff + '_imag']
    base = baseline_rows[:n]
    test = val_rows[:n]
    ref = np.hypot(base[:, real_col], base[:, imag_col])
    err = np.abs(test[:, column] - base[:, column])
    return precise_digits_vec(base[:, column], err, ref, max_precise)


def xpmath_plot_data(device, backend):
    """Digit arrays for one xpmath backend, using the shared baseline cache."""
    baseline = load_baseline_coeffs()
    values = load_backend_coeffs(device, backend)
    all_fields = [field for row in COEFF_PARTS for field in row]
    all_data = {field: {} for field in all_fields}
    for integral in ALL_INTEGRALS:
        base = baseline.get(integral)
        test = values.get(integral)
        if base is None or test is None or len(base) == 0 or len(test) == 0:
            for field in all_fields:
                all_data[field][integral] = None
            continue
        for field in all_fields:
            all_data[field][integral] = coeff_digits(base, test, field, MAX_PRECISE)
        pd_c1r = all_data['coeff1_real'][integral]
        print("  {}: {} values | coeff1_real: Min={:.2f}, Max={:.2f}, "
              "Mean={:.2f}, Median={:.2f}".format(
                  integral, len(pd_c1r), float(np.min(pd_c1r)), float(np.max(pd_c1r)),
                  float(np.mean(pd_c1r)), float(np.median(pd_c1r))))
    return all_data


def calculate_precise_digits(true_value, absolute_error, ref_scale=None, max_precise=None):
    """
    Calculate the number of precise decimal digits from absolute error.

    For quad precision (FP128), the theoretical max is ~33 decimal digits.
    We cap at 33.

    When ref_scale is provided, values that are negligible relative to the
    reference scale (< 1e-30 * ref_scale) are treated as "effectively zero".
    This avoids false 0-digit reports for imaginary parts that arise from
    _ieps50 noise (~1e-50) propagating through sqrt/log.

    Args:
        true_value: The baseline (true) value.
        absolute_error: |computed - true|.
        ref_scale: Optional reference magnitude for near-zero detection.
                   Typically the magnitude of the full complex coefficient.

    Returns:
        Number of precise decimal digits (float), capped at 33.
    """
    if max_precise is None:
        max_precise = MAX_PRECISE

    # Handle invalid inputs
    if math.isnan(true_value) or math.isnan(absolute_error) or \
       math.isinf(true_value) or math.isinf(absolute_error):
        return 0

    # Near-zero detection: if both true and computed values are negligible
    # relative to the reference scale, treat as "both effectively zero".
    # This handles _ieps50 noise (true ~ 1e-45, gpu ~ 1e-45 or 0).
    if ref_scale is not None and ref_scale > 0:
        near_zero_threshold = ref_scale * 1e-30
        if abs(true_value) < near_zero_threshold and absolute_error < near_zero_threshold:
            return max_precise

    # Error larger than true value -> zero precision
    if absolute_error > abs(true_value):
        return 0

    # Both zero -> max precision
    if true_value == 0 and absolute_error == 0:
        return max_precise

    # Error is zero -> max precision
    if absolute_error == 0:
        return max_precise

    # True value is zero -> zero precision
    if true_value == 0:
        return 0

    # Minimum representable error for DD
    min_representable_error = abs(true_value) * 10**(-max_precise)
    if absolute_error < min_representable_error:
        return max_precise

    # Normal case: -log10(|error| / |true_value|)
    return -math.log10(abs(absolute_error) / abs(true_value))


def parse_baseline(filepath):
    """
    Parse Box_true.txt and group rows by integral type.

    Returns:
        dict: {integral_type: [ParsedRow, ...]}
    """
    print("Loading baseline data from: {}".format(filepath))
    all_rows = parse_quad_file_no_header(filepath)
    print("  Loaded {} total rows".format(len(all_rows)))

    baseline_by_integral = defaultdict(list)
    for row in all_rows:
        baseline_by_integral[row.target_integral].append(row)

    print("  Found {} integrals:".format(len(baseline_by_integral)))
    for integral in sorted(baseline_by_integral.keys()):
        print("    {}: {} rows".format(integral, len(baseline_by_integral[integral])))

    return baseline_by_integral


def parse_val_file(filepath):
    """
    Parse a single *_val.txt file.

    Returns:
        list of ParsedRow, or None if file does not exist.
    """
    if not os.path.exists(filepath):
        return None

    rows = parse_quad_file_no_header(filepath)
    return rows


def compute_precise_digits_for_integral(baseline_rows, val_rows, field_name):
    """
    Compute precise digits for a given coefficient field for each test case.

    Uses the magnitude of the full complex coefficient as a reference scale
    for near-zero detection, so that _ieps50 noise in imaginary parts
    doesn't produce false 0-digit reports.

    Args:
        baseline_rows: List of ParsedRow from Box_true.txt for this integral.
        val_rows: List of ParsedRow from <INTEGRAL>_val.txt.
        field_name: Attribute name, e.g. 'coeff1_real', 'coeff2_imag'.

    Returns:
        List of precise digit values.
    """
    precise_digits = []

    n = min(len(baseline_rows), len(val_rows))
    if len(baseline_rows) != len(val_rows):
        print("  Warning: row count mismatch (baseline={}, val={}). "
              "Using first {} rows.".format(len(baseline_rows), len(val_rows), n))

    # Determine the corresponding complex coefficient for reference scale.
    # e.g. 'coeff1_real' -> 'coeff1', 'coeff2_imag' -> 'coeff2'
    coeff_name = field_name.rsplit('_', 1)[0]  # 'coeff1', 'coeff2', 'coeff3'

    for i in range(n):
        true_val = getattr(baseline_rows[i], field_name)
        test_val = getattr(val_rows[i], field_name)
        abs_error = abs(test_val - true_val)

        # Reference scale: magnitude of the full complex coefficient
        true_complex = getattr(baseline_rows[i], coeff_name)
        ref_scale = abs(true_complex)

        pd = calculate_precise_digits(true_val, abs_error, ref_scale=ref_scale,
                                      max_precise=MAX_PRECISE)
        if not math.isnan(pd):
            precise_digits.append(pd)

    return precise_digits


def create_plot(all_data):
    """
    Create 3x2 box plot grid: rows=Coeff1/2/3, cols=Real/Imag.

    Args:
        all_data: dict {field_name: {integral: [precise_digits] or None}}
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True, sharey=True)

    # Shared y limits from the extrema. Do not materialize every point as a Python float.
    y_lo = None
    y_hi = None

    for row_idx in range(3):
        for col_idx in range(2):
            field_name = COEFF_PARTS[row_idx][col_idx]
            data_for_field = all_data[field_name]

            ax = axes[row_idx][col_idx]

            # Prepare data
            positions_with_data = []
            data_with_values = []
            positions_without_data = []

            for integral_idx, integral in enumerate(ALL_INTEGRALS):
                pos = integral_idx + 1
                vals = data_for_field.get(integral)
                if vals is not None and len(vals) > 0:
                    positions_with_data.append(pos)
                    data_with_values.append(vals)
                    lo = float(np.min(vals))
                    hi = float(np.max(vals))
                    y_lo = lo if y_lo is None else min(y_lo, lo)
                    y_hi = hi if y_hi is None else max(y_hi, hi)
                else:
                    positions_without_data.append(pos)

            # Draw box plots
            if data_with_values:
                bp = ax.boxplot(data_with_values, positions=positions_with_data,
                                patch_artist=True, widths=0.6,
                                flierprops=dict(marker='o', markerfacecolor='darkorange',
                                                markeredgecolor='darkorange',
                                                markersize=3, linestyle='none',
                                                markeredgewidth=0.3))

                for patch in bp['boxes']:
                    patch.set_facecolor('yellow')
                    patch.set_edgecolor('black')
                for median in bp['medians']:
                    median.set_color('red')
                    median.set_linewidth(1.5)

            # Mark missing integrals
            for pos in positions_without_data:
                ax.text(pos, 0.5, 'N/A', ha='center', va='center',
                        fontsize=7, color='gray', fontstyle='italic')

            # Subplot title
            ax.set_title(SUBPLOT_TITLES[row_idx][col_idx], fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--')

            # X-axis labels only on the bottom row
            if row_idx == 2:
                ax.set_xticks(range(1, len(ALL_INTEGRALS) + 1))
                ax.set_xticklabels(ALL_INTEGRALS, rotation=45, ha='right', fontsize=8)
                ax.set_xlabel('Target Integral', fontsize=10)

            # Y-axis label only on the left column
            if col_idx == 0:
                ax.set_ylabel('Precise Decimal Digits', fontsize=10)

    # Set shared y-axis limits
    if y_lo is not None:
        axes[0][0].set_ylim(max(0, y_lo - 1), min(35, y_hi + 2))
    else:
        axes[0][0].set_ylim(0, 35)

    # Shared legend — outside the plot area, top right
    legend_elements = [
        Patch(facecolor='yellow', edgecolor='black',
              label=PLOT_LABEL)
    ]
    fig.legend(handles=legend_elements, loc='upper right',
               bbox_to_anchor=(1.0, 1.0), fontsize=10,
               frameon=True, fancybox=True, shadow=True)

    fig.suptitle(PLOT_TITLE, fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()

    # Save
    output_path = os.path.join(OUTPUT_DIR, OUTPUT_BASENAME)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print("\nSaved plot: {}".format(output_path))
    plt.close(fig)


def apply_backend(name, device=None):
    """Point inputs, cap, and titles at one xpmath backend.

    device selects result_xpmath/<device>/<backend>/. The host runs stay in
    result_xpmath/<backend>/.
    """
    global VAL_DIR, OUTPUT_DIR, OUTPUT_BASENAME, PLOT_LABEL, PLOT_TITLE, MAX_PRECISE
    info = BACKENDS[name]
    MAX_PRECISE = info['bits'] * math.log10(2)
    if device:
        VAL_DIR = os.path.join(DATA_DIR, 'result_xpmath', device, name)
        OUTPUT_BASENAME = 'xpmath_{}_{}_accuracy_all_coeffs.png'.format(device, name)
    else:
        VAL_DIR = os.path.join(DATA_DIR, 'result_xpmath', name)
        OUTPUT_BASENAME = 'xpmath_{}_accuracy_all_coeffs.png'.format(name)
    OUTPUT_DIR = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'xpmath_accuracy_plots')
    PLOT_LABEL = '{} vs CPU Quad'.format(info['label'])
    PLOT_TITLE = '{} vs CPU Quad Precision Baseline\nPrecise Decimal Digits (cap {:.1f})'.format(
        info['label'], MAX_PRECISE)


def _print_summary(all_data):
    print("\n" + "=" * 70)
    print("Summary:")
    print("=" * 70)
    available = [k for k, v in all_data['coeff1_real'].items()
                 if v is not None and len(v) > 0]
    missing = [k for k, v in all_data['coeff1_real'].items()
               if v is None or len(v) == 0]
    print("  Available: {} integrals: {}".format(len(available), ', '.join(available)))
    print("  Missing:   {} integrals: {}".format(len(missing), ', '.join(missing)))


def main():
    parser = argparse.ArgumentParser(description='Box accuracy vs Box_true.txt')
    parser.add_argument('--backend', choices=sorted(BACKENDS),
                        help='xpmath backend. Omit to regenerate the DDFUN plot.')
    parser.add_argument('--device', default=None,
                        help='Result subdirectory under result_xpmath/, e.g. mi250.')
    args = parser.parse_args()
    if args.backend:
        apply_backend(args.backend, device=args.device)

    print("=" * 70)
    print("Accuracy analysis (vs CPU quad baseline), cap {:.2f} digits".format(MAX_PRECISE))
    print("Metric: Precise Decimal Digits (All Coefficients, Real & Imaginary)")
    print("=" * 70)

    if args.backend:
        all_data = xpmath_plot_data(args.device, args.backend)
        _print_summary(all_data)
        print("\nGenerating plot...")
        create_plot(all_data)
        print("\n" + "=" * 70)
        print("Done!")
        print("=" * 70)
        return

    # Parse baseline
    baseline_path = os.path.join(DATA_DIR, 'Box_true.txt')
    if not os.path.exists(baseline_path):
        print("Error: Baseline file not found: {}".format(baseline_path))
        return

    baseline_by_integral = parse_baseline(baseline_path)

    # All 6 field names
    all_fields = [f for row in COEFF_PARTS for f in row]

    # Prepare storage: {field_name: {integral: [precise_digits] or None}}
    all_data = {field: {} for field in all_fields}

    # Process each integral
    print("\nProcessing individual integral files...")

    for integral in ALL_INTEGRALS:
        val_path = os.path.join(VAL_DIR, '{}_val.txt'.format(integral))

        if not os.path.exists(val_path):
            print("  {}: {} not found - skipping".format(integral, val_path))
            for field in all_fields:
                all_data[field][integral] = None
            continue

        print("  {}: loading {}...".format(integral, val_path))
        val_rows = parse_val_file(val_path)

        if val_rows is None or len(val_rows) == 0:
            print("  {}: no data parsed - skipping".format(integral))
            for field in all_fields:
                all_data[field][integral] = None
            continue

        # Get baseline rows for this integral
        if integral not in baseline_by_integral:
            print("  {}: not found in baseline - skipping".format(integral))
            for field in all_fields:
                all_data[field][integral] = None
            continue

        baseline_rows = baseline_by_integral[integral]

        for field in all_fields:
            precise_digits = compute_precise_digits_for_integral(
                baseline_rows, val_rows, field)
            all_data[field][integral] = precise_digits

        # Print summary for coeff1_real (primary metric)
        pd_c1r = all_data['coeff1_real'][integral]
        if pd_c1r:
            print("    {} values | coeff1_real: Min={:.2f}, Max={:.2f}, "
                  "Mean={:.2f}, Median={:.2f}".format(
                      len(pd_c1r), min(pd_c1r), max(pd_c1r),
                      np.mean(pd_c1r), np.median(pd_c1r)))

    # Summary
    print("\n" + "=" * 70)
    print("Summary:")
    print("=" * 70)
    available = [k for k, v in all_data['coeff1_real'].items()
                 if v is not None and len(v) > 0]
    missing = [k for k, v in all_data['coeff1_real'].items()
               if v is None or len(v) == 0]
    print("  Available: {} integrals: {}".format(len(available), ', '.join(available)))
    print("  Missing:   {} integrals: {}".format(len(missing), ', '.join(missing)))

    # Generate plot
    print("\nGenerating plot...")
    create_plot(all_data)

    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70)


if __name__ == "__main__":
    main()
