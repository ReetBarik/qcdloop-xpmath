#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Coeff1-real precise digits for xpmath backends, kept in one updatable pickle.

The pickle stores digit arrays (not raw coefficients), because the wide CSVs
carry ~32 digits and must be compared with Decimal arithmetic against
Box_true.txt, which is slow. Once a (device, tier, backend) entry is in the
pickle, plotting is instant and adding a new device does not touch old ones.

Layout of xpmath_accuracy_cache/xpmath_coeff1_real_digits.pkl:
    {'digits': {device: {tier: {backend: {integral: float64 array}}}},
     'meta':   {device: {tier: {backend: {'source': path, 'rows': n,
                                          'cap': digits cap, 'added': iso time}}}}}
    tier is 'strict' or 'fast'. Double has no tiers: it is stored under tier
    'any' and reused by both plots.

Row pairing is by integral tag and position within the tag, not by absolute
line number, so file ordering does not matter. Non-finite candidate values
are counted and scored 0 digits (and reported), never silently skipped.

Usage:
    # add CPU results (wide CSVs, preamble already stripped)
    python3 xpmath_digits_pickle.py add --device cpu \
        --dir /vast/projects/pepper_hep/qcdloop/xpmath_enabled/box \
        --pattern 'box_{be}{sfx}.csv' --cand-skip 0 \
        --double-dir /home/rbarik/qcdloop/result_xpmath/mi250/dp

    # re-run later with another --device to add it (existing entries kept;
    # pass --overwrite to recompute one)
    python3 xpmath_digits_pickle.py list
    python3 xpmath_digits_pickle.py plot --device cpu     # strict + fast PNGs
"""
import argparse
import datetime
import os
import pickle
import re
import sys
from collections import defaultdict
from decimal import Decimal, getcontext
from multiprocessing import Pool

import numpy as np

getcontext().prec = 60

HERE = os.path.dirname(os.path.abspath(__file__))
PICKLE_PATH = os.path.join(HERE, 'xpmath_accuracy_cache',
                           'xpmath_coeff1_real_digits.pkl')
PLOT_DIR = os.path.join(HERE, 'xpmath_accuracy_plots')
TRUE_PATH = '/home/rbarik/qcdloop/Box_true.txt'

PANEL_ORDER = ('ff', 'dp', 'tf', 'qf', 'dd')
BACKENDS = {
    'ff': {'bits': 48, 'label': 'FloatFloat'},
    'dp': {'bits': 53, 'label': 'Double'},
    'tf': {'bits': 72, 'label': 'TripleFloat'},
    'qf': {'bits': 96, 'label': 'QuadFloat'},
    'dd': {'bits': 106, 'label': 'DoubleDouble'},
}
ALL_INTEGRALS = [
    'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8',
    'B9', 'B10', 'B11', 'B12', 'B13', 'B14', 'B15', 'B16',
    'BIN0', 'BIN1', 'BIN2', 'BIN3', 'BIN4',
]
Y_MAX = 32
NEAR_ZERO_FLOOR = Decimal('1e-25')
ROW_RE = re.compile(r'^([^,]+),(\d+),.*?\(([^,()]+),')

_BASELINE = None  # filled in the parent before the Pool forks


def iter_coeff1_real(path, skip_lines=0):
    """Yield (tag, Decimal or None). None marks a non-finite / unparsable value."""
    with open(path) as f:
        for _ in range(skip_lines):
            if f.readline() == '':
                return
        for line in f:
            m = ROW_RE.match(line)
            if not m:
                continue
            try:
                v = Decimal(m.group(3))
                yield m.group(1), (v if v.is_finite() else None)
            except Exception:
                yield m.group(1), None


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
    for tag, v in iter_coeff1_real(path):
        by_tag[tag].append(v)
    print('baseline: {} integrals, {} rows'.format(
        len(by_tag), sum(len(v) for v in by_tag.values())), file=sys.stderr)
    return by_tag


def _digits_from_iter(rows, cap):
    seen = defaultdict(int)
    out = defaultdict(list)
    nonfinite = 0
    overflow = 0
    for tag, v in rows:
        i = seen[tag]
        seen[tag] = i + 1
        base = _BASELINE.get(tag)
        if base is None or i >= len(base):
            overflow += 1
            continue
        if v is None:
            nonfinite += 1
        out[tag].append(float(digits_for(base[i], v, cap)))
    short = {t: len(_BASELINE[t]) - n for t, n in seen.items()
             if n < len(_BASELINE[t])}
    return ({t: np.asarray(a, dtype=np.float64) for t, a in out.items()},
            nonfinite, overflow, short)


def _work(job):
    key, kind, path, skip, bits = job
    cap = Decimal(bits) * Decimal(2).log10()
    if kind == 'file':
        rows = iter_coeff1_real(path, skip)
        res = _digits_from_iter(rows, cap)
    else:  # 'dir': one <INTEGRAL>_val.txt per integral, no preamble
        def gen():
            for name in ALL_INTEGRALS:
                p = os.path.join(path, '{}_val.txt'.format(name))
                if os.path.exists(p):
                    for r in iter_coeff1_real(p, 0):
                        yield r
        res = _digits_from_iter(gen(), cap)
    return key, path, res


def load_pickle():
    if os.path.exists(PICKLE_PATH):
        with open(PICKLE_PATH, 'rb') as h:
            return pickle.load(h)
    return {'digits': {}, 'meta': {}}


def save_pickle(obj):
    os.makedirs(os.path.dirname(PICKLE_PATH), exist_ok=True)
    tmp = PICKLE_PATH + '.tmp'
    with open(tmp, 'wb') as h:
        pickle.dump(obj, h, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, PICKLE_PATH)


def cmd_add(args):
    global _BASELINE
    store = load_pickle()
    jobs = []
    for tier in ('strict', 'fast'):
        sfx = '_fast' if tier == 'fast' else ''
        for be in ('ff', 'tf', 'qf', 'dd'):
            if args.only and be not in args.only:
                continue
            path = os.path.join(args.dir, args.pattern.format(be=be, sfx=sfx))
            if not os.path.exists(path):
                print('skip (missing): {}'.format(path), file=sys.stderr)
                continue
            exists = be in store['digits'].get(args.device, {}).get(tier, {})
            if exists and not args.overwrite:
                print('skip (have {}/{}/{}; --overwrite to redo)'.format(
                    args.device, tier, be), file=sys.stderr)
                continue
            jobs.append(((tier, be), 'file', path, args.cand_skip,
                         BACKENDS[be]['bits']))
    if (args.double_dir or args.double_file) and (not args.only or 'dp' in args.only):
        exists = 'dp' in store['digits'].get(args.device, {}).get('any', {})
        if exists and not args.overwrite:
            print('skip (have double for {})'.format(args.device), file=sys.stderr)
        else:
            if args.double_file:
                jobs.append((('any', 'dp'), 'file', args.double_file,
                             args.double_skip, BACKENDS['dp']['bits']))
            else:
                jobs.append((('any', 'dp'), 'dir', args.double_dir, 0,
                             BACKENDS['dp']['bits']))
    if not jobs:
        print('nothing to do')
        return 0
    _BASELINE = load_baseline(args.true)
    with Pool(min(len(jobs), args.procs)) as pool:
        for (tier, be), path, (digs, nonfinite, overflow, short) in \
                pool.imap_unordered(_work, jobs):
            rows = sum(len(a) for a in digs.values())
            print('{}/{}/{}: {} rows, nonfinite={}, extra_rows={}, short={}'
                  .format(args.device, tier, be, rows, nonfinite, overflow, short),
                  file=sys.stderr)
            store['digits'].setdefault(args.device, {}).setdefault(tier, {})[be] = digs
            store['meta'].setdefault(args.device, {}).setdefault(tier, {})[be] = {
                'source': path, 'rows': rows, 'nonfinite': nonfinite,
                'cap': BACKENDS[be]['bits'] * float(Decimal(2).log10()),
                'added': datetime.datetime.now().isoformat(timespec='seconds'),
            }
    save_pickle(store)
    print('wrote {}'.format(PICKLE_PATH))
    return 0


def cmd_list(_args):
    store = load_pickle()
    if not store['digits']:
        print('pickle empty or missing: {}'.format(PICKLE_PATH))
        return 0
    for dev, tiers in store['digits'].items():
        for tier, bes in tiers.items():
            for be in bes:
                m = store['meta'][dev][tier][be]
                print('{:8s} {:6s} {:3s} rows={:>8d} nonfinite={:<5d} {}  {}'.format(
                    dev, tier, be, m['rows'], m.get('nonfinite', 0), m['added'],
                    m['source']))
    return 0


def draw(store, device, tier, out_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dev = store['digits'][device]
    fig, axes = plt.subplots(1, 5, figsize=(26, 5), sharex=True, sharey=True)
    for ax, be in zip(axes, PANEL_ORDER):
        info = BACKENDS[be]
        entry = dev.get('any' if be == 'dp' else tier, {}).get(be)
        positions, series = [], []
        if entry:
            for idx, integral in enumerate(ALL_INTEGRALS):
                vals = entry.get(integral)
                if vals is not None and len(vals) > 0:
                    positions.append(idx + 1)
                    series.append(vals)
        else:
            print('warning: no {}/{}/{} data'.format(device, tier, be),
                  file=sys.stderr)
        if series:
            bp = ax.boxplot(
                series, positions=positions, patch_artist=True, widths=0.6,
                flierprops=dict(marker='o', markerfacecolor='darkorange',
                                markeredgecolor='darkorange', markersize=3,
                                linestyle='none', markeredgewidth=0.3))
            for patch in bp['boxes']:
                patch.set_facecolor('yellow')
                patch.set_edgecolor('black')
            for median in bp['medians']:
                median.set_color('red')
                median.set_linewidth(1.5)
        ax.set_title('Coeff1 - Real - {}'.format(info['label']),
                     fontsize=11, fontweight='bold')
        ax.set_ylim(0, Y_MAX)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xticks(range(1, len(ALL_INTEGRALS) + 1))
        ax.set_xticklabels(ALL_INTEGRALS, rotation=45, ha='right', fontsize=7)
        ax.set_xlabel('Target Integral', fontsize=10)
    axes[0].set_ylabel('Precise Decimal Digits', fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('saved {}'.format(out_path))


def cmd_plot(args):
    store = load_pickle()
    if args.device not in store['digits']:
        print('device {!r} not in pickle (have: {})'.format(
            args.device, list(store['digits'])), file=sys.stderr)
        return 1
    for tier in args.tiers:
        out = os.path.join(PLOT_DIR, 'xpmath_{}_coeff1_real_{}.png'.format(
            args.device, tier))
        draw(store, args.device, tier, out)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd')
    sub.required = True
    a = sub.add_parser('add')
    a.add_argument('--device', required=True)
    a.add_argument('--dir', required=True)
    a.add_argument('--pattern', default='box_{be}{sfx}.csv')
    a.add_argument('--cand-skip', type=int, default=0)
    a.add_argument('--double-dir', default=None,
                   help='dir of <INTEGRAL>_val.txt double results (no preamble)')
    a.add_argument('--double-file', default=None,
                   help='one double CSV instead of --double-dir')
    a.add_argument('--double-skip', type=int, default=0,
                   help='preamble lines to skip in --double-file')
    a.add_argument('--true', default=TRUE_PATH)
    a.add_argument('--procs', type=int, default=9)
    a.add_argument('--overwrite', action='store_true')
    a.add_argument('--only', nargs='+', default=None,
                   help='restrict to these backends (ff tf qf dd dp)')
    sub.add_parser('list')
    p = sub.add_parser('plot')
    p.add_argument('--device', required=True)
    p.add_argument('--tiers', nargs='+', default=['strict', 'fast'])
    args = ap.parse_args()
    return {'add': cmd_add, 'list': cmd_list, 'plot': cmd_plot}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
