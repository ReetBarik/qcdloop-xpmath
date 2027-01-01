#!/usr/bin/env python3
"""Measure each xp backend's REAL achieved precision against Box_true.txt,
using arbitrary-precision (Decimal) arithmetic end to end so the comparison
isn't itself capped at double's ~16 digits the way float()-based parsing
would be.

Only meaningful once the candidate CSV was produced by a fmt_real() that
prints a wide (quad-ish) accumulator -- see the wide_t/to_wide() change in
examples/boxGPU_test_xp.cc and boxGPU_test_direct.cc. Running this against
the OLD %.16e-formatted output will just show every backend pinned near 16
digits, because the information was already discarded before it was ever
written to the CSV.

Usage: precise_digits_vs_box_true.py <candidate.csv> [--skip N] [--true PATH]
"""
import re
import sys
import argparse
from decimal import Decimal, getcontext, InvalidOperation
from collections import defaultdict

getcontext().prec = 60

TUPLE_RE = re.compile(r'\(([^()]*)\)')
PREFIX_RE = re.compile(r'^([^,]+),(\d+),')

NEAR_ZERO_FLOOR = Decimal('1e-25')  # true coefficient magnitudes below this
# are treated as numerically zero (catastrophic-cancellation noise in the
# FP128 reference itself) -- report as maxed-out rather than a meaningless
# ratio of two noise terms.
MAX_DIGITS = Decimal(40)  # ceiling on what's reportable: Box_true.txt is
# itself only ~30-34 significant decimal digits (FP128), so nothing beyond
# that is a real measurement either.


def parse_line(line):
    m = PREFIX_RE.match(line)
    if not m:
        return None
    tag, idx = m.group(1), int(m.group(2))
    tuples = TUPLE_RE.findall(line)
    if len(tuples) != 3:
        return None
    coeffs = []
    for t in tuples:
        parts = t.split(',')
        if len(parts) != 2:
            return None
        try:
            coeffs.append((Decimal(parts[0]), Decimal(parts[1])))
        except InvalidOperation:
            coeffs.append((None, None))
    return tag, idx, coeffs


def load(path, skip=0):
    data = {}
    with open(path) as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            line = line.strip()
            if not line:
                continue
            parsed = parse_line(line)
            if parsed is None:
                continue
            tag, idx, coeffs = parsed
            data[(tag, idx)] = coeffs
    return data


def digits_for(true_val, test_val):
    if true_val is None or test_val is None:
        return None
    abs_err = abs(test_val - true_val)
    abs_true = abs(true_val)
    if abs_true < NEAR_ZERO_FLOOR and abs_err < NEAR_ZERO_FLOOR:
        return MAX_DIGITS
    if abs_err == 0:
        return MAX_DIGITS
    if abs_true == 0:
        return Decimal(0)
    ratio = abs_err / abs_true
    if ratio >= 1:
        return Decimal(0)
    d = -ratio.log10()
    return min(d, MAX_DIGITS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('candidate')
    ap.add_argument('--skip', type=int, default=3)
    ap.add_argument('--true', default='/home/rbarik/qcdloop/Box_true.txt')
    args = ap.parse_args()

    print(f"Loading reference {args.true} ...", file=sys.stderr)
    true_data = load(args.true, skip=0)
    print(f"  {len(true_data)} rows", file=sys.stderr)

    print(f"Loading candidate {args.candidate} ...", file=sys.stderr)
    cand_data = load(args.candidate, skip=args.skip)
    print(f"  {len(cand_data)} rows", file=sys.stderr)

    per_tag_digits = defaultdict(list)
    missing = 0
    for key, true_coeffs in true_data.items():
        cand_coeffs = cand_data.get(key)
        if cand_coeffs is None:
            missing += 1
            continue
        tag = key[0]
        for (tre, tim), (cre, cim) in zip(true_coeffs, cand_coeffs):
            dr = digits_for(tre, cre)
            di = digits_for(tim, cim)
            if dr is not None:
                per_tag_digits[tag].append(dr)
            if di is not None:
                per_tag_digits[tag].append(di)

    print(f"\n=== {args.candidate} vs {args.true} ===")
    print(f"missing_in_candidate: {missing}")
    print(f"{'tag':6s} {'n':>8s} {'min':>8s} {'median':>8s} {'max':>8s} "
          f"{'floor(med)':>11s} {'ceil(med)':>10s}")
    all_meds = []
    for tag in sorted(per_tag_digits, key=lambda t: (len(t), t)):
        vals = sorted(per_tag_digits[tag])
        n = len(vals)
        med = vals[n // 2]
        all_meds.append(med)
        print(f"{tag:6s} {n:8d} {float(vals[0]):8.2f} {float(med):8.2f} "
              f"{float(vals[-1]):8.2f} {int(med):11d} {-int(-med):10d}")

    if all_meds:
        overall = sorted(all_meds)[len(all_meds) // 2]
        print(f"\noverall median across tags: {float(overall):.2f}  "
              f"(floor={int(overall)}, ceil={-int(-overall)})")


if __name__ == '__main__':
    sys.exit(main())
