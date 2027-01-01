#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Coeff1 real precise digits for five xpmath backends, one row of panels.

Same visual layout as plot_xpmath_coeff1_real.py (mi250 version), but uses
Decimal arithmetic end to end instead of csv_parser.py's float()-based
parsing, so backends above double precision (dd/qf/tf) aren't silently
capped at double's ~16 digits before the comparison even happens. Only
meaningful against candidate CSVs written by the wide-precision fmt_real()
(see wide_t/to_wide() in boxGPU_test_direct.cc / boxGPU_test_xp.cc).

Usage:
    python3 plot_xpmath_coeff1_real_wide.py --device gb300 \
        --dir /home/rbarik/qcdloop/result_xpmath/gb_sweep/accuracy \
        --pattern 'gb300_direct_{be}.csv'
"""
import os
import re
import sys
import argparse
from collections import defaultdict
from decimal import Decimal, getcontext

import numpy as np
import matplotlib.pyplot as plt

getcontext().prec = 60

PANEL_ORDER = ('ff', 'dp', 'tf', 'qf', 'dd')
BACKENDS = {
    'ff': {'bits': 48, 'label': 'FloatFloat', 'file_tag': 'ff'},
    'dp': {'bits': 53, 'label': 'Double', 'file_tag': 'double'},
    'tf': {'bits': 72, 'label': 'TripleFloat', 'file_tag': 'tf'},
    'qf': {'bits': 96, 'label': 'QuadFloat', 'file_tag': 'qf'},
    'dd': {'bits': 106, 'label': 'DoubleDouble', 'file_tag': 'dd'},
}
ALL_INTEGRALS = [
    'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8',
    'B9', 'B10', 'B11', 'B12', 'B13', 'B14', 'B15', 'B16',
    'BIN0', 'BIN1', 'BIN2', 'BIN3', 'BIN4',
]
Y_MAX = 32
NEAR_ZERO_FLOOR = Decimal('1e-25')

# Captures (tag, test_id, coeff1_real) only -- skips the mu2/ms/ps arrays
# (which contain no parens) and coeff1_imag/coeff2/coeff3 (not needed).
ROW_RE = re.compile(r'^([^,]+),(\d+),.*?\(([^,()]+),')


def iter_coeff1_real(path, skip_lines=0):
    with open(path) as f:
        for _ in range(skip_lines):
            if f.readline() == '':
                return
        for line in f:
            m = ROW_RE.match(line)
            if not m:
                continue
            try:
                yield m.group(1), Decimal(m.group(3))
            except Exception:
                continue


def digits_for(true_val, test_val, max_digits):
    abs_err = abs(test_val - true_val)
    abs_true = abs(true_val)
    if abs_true < NEAR_ZERO_FLOOR and abs_err < NEAR_ZERO_FLOOR:
        return max_digits
    if abs_err == 0:
        return max_digits
    if abs_true == 0:
        return Decimal(0)
    ratio = abs_err / abs_true
    if ratio >= 1:
        return Decimal(0)
    return min(-ratio.log10(), max_digits)


def load_baseline(path):
    print('Loading baseline {} ...'.format(path), file=sys.stderr)
    out = list(iter_coeff1_real(path, skip_lines=0))
    print('  {} rows'.format(len(out)), file=sys.stderr)
    return out


def compute_backend_digits(baseline, cand_path, cand_skip, max_digits):
    by_tag = defaultdict(list)
    n = 0
    mismatches = 0
    for (ttag, tval), (ctag, cval) in zip(baseline, iter_coeff1_real(cand_path, cand_skip)):
        n += 1
        if ttag != ctag:
            mismatches += 1
            continue
        by_tag[ttag].append(float(digits_for(tval, cval, max_digits)))
    print('  {} rows compared, {} tag mismatches'.format(n, mismatches), file=sys.stderr)
    return by_tag


def draw(device, data_dir, pattern, true_path, cand_skip, out_path):
    baseline = load_baseline(true_path)
    fig, axes = plt.subplots(1, 5, figsize=(26, 5), sharex=True, sharey=True)
    for ax, key in zip(axes, PANEL_ORDER):
        info = BACKENDS[key]
        cap = Decimal(info['bits']) * Decimal(2).log10()
        cand_path = os.path.join(data_dir, pattern.format(be=info['file_tag']))
        print('Backend {} ({}): {}'.format(key, info['label'], cand_path), file=sys.stderr)
        by_tag = compute_backend_digits(baseline, cand_path, cand_skip, cap)
        positions, series = [], []
        for idx, integral in enumerate(ALL_INTEGRALS):
            vals = by_tag.get(integral)
            if vals:
                positions.append(idx + 1)
                series.append(vals)
                print('    {} median {:.2f}'.format(integral, float(np.median(vals))), file=sys.stderr)
        if series:
            bp = ax.boxplot(
                series, positions=positions, patch_artist=True, widths=0.6,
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
        ax.set_title('Coeff1 - Real - {}'.format(info['label']), fontsize=11, fontweight='bold')
        ax.set_ylim(0, Y_MAX)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xticks(range(1, len(ALL_INTEGRALS) + 1))
        ax.set_xticklabels(ALL_INTEGRALS, rotation=45, ha='right', fontsize=7)
        ax.set_xlabel('Target Integral', fontsize=10)

    axes[0].set_ylabel('Precise Decimal Digits', fontsize=10)
    fig.suptitle('xpmath {} vs CPU Quad (Box_true.txt) -- Decimal-exact comparison'.format(device),
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('Saved {}'.format(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='gb300')
    ap.add_argument('--dir', default='/home/rbarik/qcdloop/result_xpmath/gb_sweep/accuracy')
    ap.add_argument('--pattern', default='gb300_direct_{be}.csv')
    ap.add_argument('--true', default='/home/rbarik/qcdloop/Box_true.txt')
    ap.add_argument('--cand-skip', type=int, default=3)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    out_path = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'xpmath_accuracy_plots',
        'xpmath_{}_coeff1_real_wide.png'.format(args.device))
    draw(args.device, args.dir, args.pattern, args.true, args.cand_skip, out_path)


if __name__ == '__main__':
    sys.exit(main())
