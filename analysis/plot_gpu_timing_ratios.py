#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPU box kernel-time ratios from the curated 12.8M timing tables.

Rebuilds figures/GPU/box_kernel_time_ratios.{png,pdf} from
results/B300/timing/timing_12800000.csv and
results/B200/timing/timing_12800000.csv.

Each row is a grouped-bar comparison of B300 and B200:
  ff_fast / double, tf_fast / dd_fast, qf_fast / dd_fast.

Time is the table Time column (kernel launch + fence) at batch 12800000.

Python 3.6 compatible.

    python3 analysis/plot_gpu_timing_ratios.py
"""
from __future__ import print_function

import argparse
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_B300 = os.path.join(REPO_ROOT, 'results', 'B300', 'timing',
                             'timing_12800000.csv')
DEFAULT_B200 = os.path.join(REPO_ROOT, 'results', 'B200', 'timing',
                             'timing_12800000.csv')
DEFAULT_PNG = os.path.join(REPO_ROOT, 'figures', 'GPU',
                           'box_kernel_time_ratios.png')
DEFAULT_PDF = os.path.join(REPO_ROOT, 'figures', 'GPU',
                           'box_kernel_time_ratios.pdf')

EXPECTED_COLUMNS = ['Integral', 'Precision', 'Tier', 'BatchSize', 'Time']
EXPECTED_ROWS = 105
EXPECTED_BATCH = 12800000
INTEGRALS = [
    'BIN0', 'BIN1', 'BIN2', 'BIN3', 'BIN4',
    'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8',
    'B9', 'B10', 'B11', 'B12', 'B13', 'B14', 'B15', 'B16',
]
PRECISIONS = ['double', 'ff', 'tf', 'qf', 'dd']

GPU_COLORS = {
    'B300': '#4C78A8',
    'B200': '#F58518',
}

ROWS = [
    {
        'num': 'ff',
        'den': 'double',
        'ylabel': 'ff_fast / double',
    },
    {
        'num': 'tf',
        'den': 'dd',
        'ylabel': 'tf_fast / dd_fast',
    },
    {
        'num': 'qf',
        'den': 'dd',
        'ylabel': 'qf_fast / dd_fast',
    },
]

B300_FF_FASTER = ['B1', 'B2', 'B4', 'B6', 'B7', 'B8', 'B9', 'B11', 'B14']


class TableError(Exception):
    pass


def load_table(path, label):
    if not os.path.isfile(path):
        raise TableError('{} table missing: {}'.format(label, path))
    with open(path) as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != EXPECTED_COLUMNS:
            raise TableError(
                '{} table has columns {}, expected {}'.format(
                    label, reader.fieldnames, EXPECTED_COLUMNS))
        rows = list(reader)
    if len(rows) != EXPECTED_ROWS:
        raise TableError(
            '{} table has {} data rows, expected {}'.format(
                label, len(rows), EXPECTED_ROWS))

    times = {}
    for i, row in enumerate(rows, 2):
        integral = row['Integral']
        precision = row['Precision']
        try:
            batch = int(row['BatchSize'])
        except (TypeError, ValueError):
            raise TableError(
                '{} line {}: BatchSize is not an integer: {!r}'.format(
                    label, i, row['BatchSize']))
        if batch != EXPECTED_BATCH:
            raise TableError(
                '{} line {}: BatchSize {}, expected {}'.format(
                    label, i, batch, EXPECTED_BATCH))
        try:
            time = float(row['Time'])
        except (TypeError, ValueError):
            raise TableError(
                '{} line {}: Time is not a float: {!r}'.format(
                    label, i, row['Time']))
        if not math.isfinite(time) or time <= 0.0:
            raise TableError(
                '{} line {}: Time must be positive and finite, got {}'.format(
                    label, i, time))
        key = (integral, precision)
        if key in times:
            raise TableError(
                '{} table has duplicate pair {} / {}'.format(
                    label, integral, precision))
        times[key] = time

    missing = [
        '{} / {}'.format(integral, precision)
        for integral in INTEGRALS
        for precision in PRECISIONS
        if (integral, precision) not in times
    ]
    extra = [
        '{} / {}'.format(integral, precision)
        for integral, precision in times
        if integral not in INTEGRALS or precision not in PRECISIONS
    ]
    if missing:
        raise TableError(
            '{} table missing integral/precision pairs: {}'.format(
                label, ', '.join(missing)))
    if extra:
        raise TableError(
            '{} table has unexpected integral/precision pairs: {}'.format(
                label, ', '.join(extra)))
    return times


def ratios_for(times, num, den):
    return [times[(integral, num)] / times[(integral, den)]
            for integral in INTEGRALS]


def net_ratio(times, num, den):
    num_sum = sum(times[(integral, num)] for integral in INTEGRALS)
    den_sum = sum(times[(integral, den)] for integral in INTEGRALS)
    return num_sum / den_sum


def about(value, expected, rel=0.02, abs_tol=0.015):
    return abs(value - expected) <= max(abs_tol, rel * abs(expected))


def check_pin_results(b300, b200):
    failures = []

    ff_b300 = ratios_for(b300, 'ff', 'double')
    faster = [INTEGRALS[i] for i, ratio in enumerate(ff_b300) if ratio < 1.0]
    slower = [INTEGRALS[i] for i, ratio in enumerate(ff_b300) if ratio > 1.0]
    print('B300 ff_fast vs double: faster {} / 21, slower {} / 21'.format(
        len(faster), len(slower)))
    print('  faster: {}'.format(', '.join(faster)))
    print('  slower: {}'.format(', '.join(slower)))
    if faster != B300_FF_FASTER or len(faster) != 9 or len(slower) != 12:
        failures.append(
            'B300 ff_fast faster/slower counts or faster-integral list')

    ff_b200 = ratios_for(b200, 'ff', 'double')
    b200_slower = [INTEGRALS[i] for i, ratio in enumerate(ff_b200) if ratio > 1.0]
    print('B200 ff_fast vs double: slower {} / 21'.format(len(b200_slower)))
    if len(b200_slower) != 21:
        failures.append('B200 ff_fast slower on 21 of 21 integrals')

    net_expected = [
        ('B300', b300, 'ff', 'double', 4.95),
        ('B300', b300, 'tf', 'dd', 0.82),
        ('B300', b300, 'qf', 'dd', 3.15),
        ('B200', b200, 'ff', 'double', 21.5),
        ('B200', b200, 'tf', 'dd', 4.29),
        ('B200', b200, 'qf', 'dd', 16.5),
    ]
    print('Net kernel-time ratios from 21-integral sums:')
    for gpu, times, num, den, expected in net_expected:
        value = net_ratio(times, num, den)
        print('  {} {} / {}: {:.4f} (about {})'.format(
            gpu, num, den, value, expected))
        if not about(value, expected):
            failures.append(
                '{} net {} / {} = {:.4f}, expected about {}'.format(
                    gpu, num, den, value, expected))

    range_expected = [
        ('B300', b300, 'ff', 'double', 0.36, 11.7),
        ('B200', b200, 'ff', 'double', 3.13, 91.6),
        ('B300', b300, 'tf', 'dd', 0.19, 1.29),
        ('B200', b200, 'tf', 'dd', 3.42, 11.4),
        ('B300', b300, 'qf', 'dd', 0.75, 4.10),
        ('B200', b200, 'qf', 'dd', 13.1, 39.6),
    ]
    print('Ratio ranges:')
    for gpu, times, num, den, exp_min, exp_max in range_expected:
        values = ratios_for(times, num, den)
        vmin = min(values)
        vmax = max(values)
        print('  {} {} / {}: {:.4f} to {:.4f} (about {} to {})'.format(
            gpu, num, den, vmin, vmax, exp_min, exp_max))
        if not about(vmin, exp_min) or not about(vmax, exp_max):
            failures.append(
                '{} {} / {} range {:.4f} to {:.4f}, expected about {} to {}'.format(
                    gpu, num, den, vmin, vmax, exp_min, exp_max))

    if failures:
        for item in failures:
            print('CHECK FAILED: {}'.format(item), file=sys.stderr)
        raise SystemExit('pin-result checks failed')
    print('All pin-result checks passed.')


def format_pow2(value, _pos):
    if value <= 0.0:
        return ''
    exponent = math.log(value, 2.0)
    nearest = int(round(exponent))
    if abs(exponent - nearest) > 1e-8:
        return ''
    if nearest >= 0:
        return '{:d}'.format(int(round(value)))
    return r'$1/{:d}$'.format(int(round(1.0 / value)))


def pow2_floor(value):
    return 2.0 ** math.floor(math.log(value, 2.0))


def pow2_ceil(value):
    return 2.0 ** math.ceil(math.log(value, 2.0))


def plot_figure(b300, b200, png_path, pdf_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import LogLocator, FuncFormatter, NullLocator

    n = len(INTEGRALS)
    x = list(range(n))
    width = 0.38
    b300_x = [xi - width / 2.0 for xi in x]
    b200_x = [xi + width / 2.0 for xi in x]

    fig, axes = plt.subplots(
        3, 1, figsize=(12.4, 9.0), sharex=True,
        gridspec_kw={'hspace': 0.16})

    for ax, spec in zip(axes, ROWS):
        y_b300 = ratios_for(b300, spec['num'], spec['den'])
        y_b200 = ratios_for(b200, spec['num'], spec['den'])
        ax.bar(b300_x, y_b300, width=width, color=GPU_COLORS['B300'],
               label='B300', zorder=3)
        ax.bar(b200_x, y_b200, width=width, color=GPU_COLORS['B200'],
               label='B200', zorder=3)
        ax.axhline(1.0, color='0.25', linestyle='--', linewidth=1.0, zorder=4)
        ax.set_yscale('log', base=2)
        ymin = min(min(y_b300), min(y_b200), 1.0)
        ymax = max(max(y_b300), max(y_b200), 1.0)
        ylo = pow2_floor(ymin)
        yhi = pow2_ceil(ymax)
        if ylo >= ymin:
            ylo /= 2.0
        if yhi <= ymax:
            yhi *= 2.0
        ax.set_ylim(ylo, yhi)
        ax.yaxis.set_major_locator(LogLocator(base=2, numticks=16))
        ax.yaxis.set_major_formatter(FuncFormatter(format_pow2))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylabel(spec['ylabel'])
        ax.set_xlim(-0.6, n - 0.4)
        ax.yaxis.grid(True, which='major', linestyle=':', linewidth=0.6,
                      alpha=0.55, zorder=0)
        ax.set_axisbelow(True)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(INTEGRALS, rotation=0, fontsize=8)
    axes[-1].set_xlabel('Integral')
    fig.align_ylabels(axes)

    legend_handles = [
        Patch(facecolor=GPU_COLORS['B300'], edgecolor='none', label='B300'),
        Patch(facecolor=GPU_COLORS['B200'], edgecolor='none', label='B200'),
    ]
    fig.legend(handles=legend_handles, loc='upper center', ncol=2,
               frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.07)

    for path in (png_path, pdf_path):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        fig.savefig(path, dpi=160, bbox_inches='tight')
        print('wrote {}'.format(path))
    plt.close(fig)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description='Rebuild the GPU box kernel-time ratio figure.')
    parser.add_argument('--b300', default=DEFAULT_B300,
                        help='curated B300 timing table')
    parser.add_argument('--b200', default=DEFAULT_B200,
                        help='curated B200 timing table')
    parser.add_argument('--png', default=DEFAULT_PNG)
    parser.add_argument('--pdf', default=DEFAULT_PDF)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        b300 = load_table(args.b300, 'B300')
        b200 = load_table(args.b200, 'B200')
    except TableError as exc:
        raise SystemExit(str(exc))
    plot_figure(b300, b200, args.png, args.pdf)
    check_pin_results(b300, b200)
    return 0


if __name__ == '__main__':
    sys.exit(main())
