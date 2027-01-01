#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Coeff1-real digit histograms for the CPU 100k box campaign.

The committed figure is rebuilt from results/CPU/accuracy/coeff1_real_histogram.csv.
A full rescoring reads the raw CSVs under $WORK and Box_true.txt, then writes a
fresh histogram table.

Python 3.6 compatible.
"""
from __future__ import print_function

import argparse
import csv
import os
import re
import sys
from collections import defaultdict
from decimal import Decimal, getcontext
from multiprocessing import Pool

import numpy as np

getcontext().prec = 60

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_HIST = os.path.join(REPO_ROOT, 'results', 'CPU', 'accuracy',
                            'coeff1_real_histogram.csv')
DEFAULT_FIG = os.path.join(REPO_ROOT, 'figures', 'CPU',
                           'coeff1_real_digit_histograms.png')
DEFAULT_SUMMARY = os.path.join(REPO_ROOT, 'results', 'CPU', 'accuracy',
                               'coeff1_real_digit_summary.txt')

EXPECTED_ROWS = 2100000
NEAR_ZERO_FLOOR = Decimal('1e-25')
ROW_RE = re.compile(r'^([^,]+),(\d+),.*?\(([^,()]+),')
XMAX = 32.0
BIN_WIDTH = 0.5

ALL_INTEGRALS = [
    'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8',
    'B9', 'B10', 'B11', 'B12', 'B13', 'B14', 'B15', 'B16',
    'BIN0', 'BIN1', 'BIN2', 'BIN3', 'BIN4',
]

BACKENDS = [
    ('dp', 'box_dp.csv', 53, 'double', False),
    ('ff', 'box_ff.csv', 48, 'ff', False),
    ('ff_fast', 'box_ff_fast.csv', 48, 'ff_fast', True),
    ('tf', 'box_tf.csv', 72, 'tf', False),
    ('tf_fast', 'box_tf_fast.csv', 72, 'tf_fast', True),
    ('qf', 'box_qf.csv', 96, 'qf', False),
    ('qf_fast', 'box_qf_fast.csv', 96, 'qf_fast', True),
    ('dd', 'box_dd.csv', 106, 'dd', False),
    ('dd_fast', 'box_dd_fast.csv', 106, 'dd_fast', True),
]

SERIES = [
    ('ff', 'ff', '#d62728', '-'),
    ('ff_fast', 'ff_fast', '#ff9896', '--'),
    ('dp', 'double', '#1f77b4', '-'),
    ('tf', 'tf', '#2ca02c', '-'),
    ('tf_fast', 'tf_fast', '#98df8a', '--'),
    ('qf', 'qf', '#9467bd', '-'),
    ('qf_fast', 'qf_fast', '#c5b0d5', '--'),
    ('dd', 'dd', '#ff7f0e', '-'),
    ('dd_fast', 'dd_fast', '#e377c2', '--'),
]

_BASELINE = None


class PairingError(Exception):
    pass


def cap_for_bits(bits):
    return Decimal(bits) * Decimal(2).log10()


def parse_coeff1_real(line):
    m = ROW_RE.match(line)
    if not m:
        raise PairingError('unparsable row (no tag/coeff1): {!r}'.format(line[:160]))
    tag = m.group(1)
    raw = m.group(3)
    try:
        v = Decimal(raw)
    except Exception:
        return tag, None
    if not v.is_finite():
        return tag, None
    return tag, v


def digits_for(true_val, test_val, max_digits):
    if test_val is None:
        return Decimal(0)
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
    by_tag = defaultdict(list)
    n = 0
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                raise PairingError('empty baseline line {}'.format(lineno))
            tag, v = parse_coeff1_real(line)
            if v is None:
                raise PairingError(
                    'baseline line {} tag {} has non-finite coeff1 real'.format(
                        lineno, tag))
            by_tag[tag].append(v)
            n += 1
    if n != EXPECTED_ROWS:
        raise PairingError('baseline has {} rows, expected {}'.format(n, EXPECTED_ROWS))
    missing = [t for t in ALL_INTEGRALS if t not in by_tag]
    extra = [t for t in by_tag if t not in ALL_INTEGRALS]
    if missing or extra:
        raise PairingError('baseline tags missing={} extra={}'.format(missing, extra))
    for t in ALL_INTEGRALS:
        if len(by_tag[t]) != 100000:
            raise PairingError('baseline tag {} has {} rows'.format(t, len(by_tag[t])))
    return by_tag


def score_backend(job):
    csv_dir, key, csv_name, bits = job
    path = os.path.join(csv_dir, csv_name)
    cap = cap_for_bits(bits)
    seen = defaultdict(int)
    digits = np.empty(EXPECTED_ROWS, dtype=np.float64)
    n = 0
    n_zero = 0
    n_cap = 0
    n_nonfinite = 0
    dmin = None
    dmax = None

    with open(path) as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                raise PairingError('{}: empty line {}'.format(csv_name, lineno))
            tag, v = parse_coeff1_real(line)
            base = _BASELINE.get(tag)
            if base is None:
                raise PairingError(
                    '{} line {}: tag {!r} is not in Box_true'.format(
                        csv_name, lineno, tag))
            i = seen[tag]
            if i >= len(base):
                raise PairingError(
                    '{} line {}: extra row for tag {}'.format(csv_name, lineno, tag))
            seen[tag] = i + 1
            if v is None:
                n_nonfinite += 1
                d = Decimal(0)
            else:
                d = digits_for(base[i], v, cap)
            if d == 0:
                n_zero += 1
            if d == cap:
                n_cap += 1
            if dmin is None or d < dmin:
                dmin = d
            if dmax is None or d > dmax:
                dmax = d
            digits[n] = float(d)
            n += 1
            if n > EXPECTED_ROWS:
                raise PairingError('{}: more than {} rows'.format(csv_name, EXPECTED_ROWS))

    if n != EXPECTED_ROWS:
        raise PairingError('{}: scored {} rows, expected {}'.format(
            csv_name, n, EXPECTED_ROWS))
    for t in ALL_INTEGRALS:
        if seen.get(t, 0) != len(_BASELINE[t]):
            raise PairingError('{}: pairing incomplete for {}'.format(csv_name, t))

    meta = {
        'backend': key,
        'n': int(n),
        'bits': bits,
        'cap': float(cap),
        'min': float(dmin),
        'median': float(np.median(digits)),
        'max': float(dmax),
        'n_zero': int(n_zero),
        'n_cap': int(n_cap),
        'n_nonfinite': int(n_nonfinite),
    }
    return meta, digits


def histogram_rows(digit_map):
    bins = np.arange(0.0, XMAX + BIN_WIDTH, BIN_WIDTH)
    rows = []
    for key, _csv, _bits, _label, _fast in BACKENDS:
        vals = digit_map[key]
        counts, edges = np.histogram(vals, bins=bins)
        n = float(vals.size)
        for left, right, count in zip(edges[:-1], edges[1:], counts):
            rows.append({
                'backend': key,
                'bin_left': float(left),
                'bin_right': float(right),
                'count': int(count),
                'fraction': float(count) / n,
            })
    return rows


def write_histogram(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        writer = csv.DictWriter(
            f, fieldnames=['backend', 'bin_left', 'bin_right', 'count', 'fraction'])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                'backend': row['backend'],
                'bin_left': '{:.1f}'.format(row['bin_left']),
                'bin_right': '{:.1f}'.format(row['bin_right']),
                'count': str(row['count']),
                'fraction': '{:.16e}'.format(row['fraction']),
            })


def load_histogram(path):
    by_backend = defaultdict(list)
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            by_backend[row['backend']].append({
                'bin_left': float(row['bin_left']),
                'bin_right': float(row['bin_right']),
                'count': int(row['count']),
                'fraction': float(row['fraction']),
            })
    missing = [key for key, _csv, _bits, _label, _fast in BACKENDS
               if key not in by_backend]
    if missing:
        raise SystemExit('histogram missing backends: {}'.format(', '.join(missing)))
    return by_backend


def write_summary(path, metas):
    lines = []
    lines.append('CPU coeff1-real precise digits vs Box_true.txt')
    lines.append('metric: Decimal precise digits, per-backend cap = bits * log10(2)')
    lines.append('pairing: integral tag + position within tag')
    lines.append('')
    header = '{:<8s} {:>9s} {:>10s} {:>10s} {:>10s} {:>10s} {:>10s} {:>12s} {:>10s}'.format(
        'backend', 'n', 'min', 'median', 'max', 'n_zero', 'n_cap', 'n_nonfinite', 'cap')
    lines.append(header)
    by_key = {m['backend']: m for m in metas}
    for key, _csv, _bits, _label, _fast in BACKENDS:
        m = by_key[key]
        lines.append('{:<8s} {:9d} {:10.6f} {:10.6f} {:10.6f} {:10d} {:10d} {:12d} {:10.6f}'.format(
            key, m['n'], m['min'], m['median'], m['max'],
            m['n_zero'], m['n_cap'], m['n_nonfinite'], m['cap']))
    lines.append('')
    lines.append('All backends paired {} coeff1-real points.'.format(EXPECTED_ROWS))
    text = '\n'.join(lines) + '\n'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as h:
        h.write(text)
    return text


def plot_histogram(by_backend, fig_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(8.8, 5.4))
    for key, label, color, ls in SERIES:
        rows = by_backend[key]
        xs = []
        ys = []
        for row in rows:
            xs.extend([row['bin_left'], row['bin_right']])
            ys.extend([row['fraction'], row['fraction']])
        ax.plot(xs, ys, color=color, linestyle=ls, linewidth=1.7, label=label)
    ax.set_xlim(0.0, XMAX)
    ax.set_xticks(np.arange(0, XMAX + 1, 2))
    ax.set_yscale('log')
    ax.set_xlabel('correct decimal digits of Real part of leading coeff. relative to quad precision')
    ax.set_ylabel('Fraction of 2.1M input configurations')
    ax.legend(loc='upper left', frameon=True, fontsize=9, ncol=2)
    ax.grid(True, which='both', alpha=0.3, linestyle=':')
    fig.tight_layout()
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    fig.savefig(fig_path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def cmd_plot(args):
    by_backend = load_histogram(args.hist)
    plot_histogram(by_backend, args.fig)
    print('wrote {}'.format(args.fig))
    return 0


def cmd_score(args):
    global _BASELINE
    csv_dir = args.csv_dir
    true_path = args.true
    if not os.path.isfile(true_path):
        raise SystemExit('missing Box_true.txt: {}'.format(true_path))
    missing = []
    for _key, csv_name, _bits, _label, _fast in BACKENDS:
        path = os.path.join(csv_dir, csv_name)
        if not os.path.exists(path):
            missing.append(path)
    if missing:
        raise SystemExit('missing CSVs:\n  ' + '\n  '.join(missing))

    print('loading {}'.format(true_path), file=sys.stderr)
    _BASELINE = load_baseline(true_path)

    jobs = [(csv_dir, key, csv_name, bits)
            for key, csv_name, bits, _label, _fast in BACKENDS]
    nproc = max(1, min(args.procs, len(jobs)))
    metas = []
    digit_map = {}
    with Pool(nproc) as pool:
        for meta, digits in pool.imap_unordered(score_backend, jobs):
            metas.append(meta)
            digit_map[meta['backend']] = digits
            print('{backend}: n={n} min={min:.6f} median={median:.6f} max={max:.6f}'.format(
                **meta), file=sys.stderr)

    metas.sort(key=lambda m: [b[0] for b in BACKENDS].index(m['backend']))
    rows = histogram_rows(digit_map)
    write_histogram(args.hist, rows)
    write_summary(args.summary, metas)
    plot_histogram(load_histogram(args.hist), args.fig)
    print('wrote {}'.format(args.hist))
    print('wrote {}'.format(args.summary))
    print('wrote {}'.format(args.fig))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd')
    p = sub.add_parser('plot', help='rebuild the figure from the committed histogram table')
    p.add_argument('--hist', default=DEFAULT_HIST)
    p.add_argument('--fig', default=DEFAULT_FIG)
    s = sub.add_parser('score', help='rescore raw CSVs against Box_true.txt')
    s.add_argument('--csv-dir', required=True)
    s.add_argument('--true', required=True)
    s.add_argument('--hist', default=DEFAULT_HIST)
    s.add_argument('--summary', default=DEFAULT_SUMMARY)
    s.add_argument('--fig', default=DEFAULT_FIG)
    s.add_argument('--procs', type=int, default=4)
    args = ap.parse_args()
    if args.cmd == 'plot':
        return cmd_plot(args)
    if args.cmd == 'score':
        return cmd_score(args)
    ap.print_help()
    return 2


if __name__ == '__main__':
    sys.exit(main())
