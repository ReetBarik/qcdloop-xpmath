#!/usr/bin/env python3
"""Validate a boxGPU_test{,_direct}* accuracy-mode (mode=1) output file
against the FP128 ground-truth reference Box_true.txt, aligned by
(Target Integral, Test ID). Reports per-integral max/median relative
(or absolute, near zero) error across the 3 Laurent coefficients, plus
NaN/Inf and missing-row counts.

Usage: compare_against_box_true.py <candidate.csv> [--skip N] [--true PATH]
"""
import re
import sys
import math
import argparse
from collections import defaultdict

TUPLE_RE = re.compile(r'\(([^()]*)\)')
PREFIX_RE = re.compile(r'^([^,]+),(\d+),')

ABS_FLOOR = 1e-12  # below this magnitude, treat the true coefficient as
# numerically zero and report absolute (not relative) error. Needed because
# the FP128 reference itself carries catastrophic-cancellation noise on
# analytically-zero quantities (e.g. down at 1e-30-1e-40) -- dividing a
# double-precision candidate's own ~1e-16 roundoff by that noise floor
# produces meaningless relative errors of 1e20+ that look like bugs but
# aren't (see B3/B4 Coeff1 precedent in project memory).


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
            coeffs.append((float(parts[0]), float(parts[1])))
        except ValueError:
            coeffs.append((float('nan'), float('nan')))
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


def rel_or_abs_err(a, b):
    if math.isnan(a) or math.isnan(b):
        return float('nan')
    if abs(b) > ABS_FLOOR:
        return abs(a - b) / abs(b)
    return abs(a - b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('candidate')
    ap.add_argument('--skip', type=int, default=3, help='header lines to skip in candidate file')
    ap.add_argument('--true', default='/home/rbarik/qcdloop/Box_true.txt')
    args = ap.parse_args()

    print(f"Loading reference {args.true} ...", file=sys.stderr)
    true_data = load(args.true, skip=0)
    print(f"  {len(true_data)} reference rows loaded", file=sys.stderr)

    print(f"Loading candidate {args.candidate} ...", file=sys.stderr)
    cand_data = load(args.candidate, skip=args.skip)
    print(f"  {len(cand_data)} candidate rows loaded", file=sys.stderr)

    missing = 0
    nan_rows = 0
    per_tag_errs = defaultdict(list)

    for key, true_coeffs in true_data.items():
        cand_coeffs = cand_data.get(key)
        if cand_coeffs is None:
            missing += 1
            continue
        tag = key[0]
        row_nan = False
        for (tre, tim), (cre, cim) in zip(true_coeffs, cand_coeffs):
            if math.isnan(cre) or math.isnan(cim):
                row_nan = True
                continue
            per_tag_errs[tag].append(rel_or_abs_err(cre, tre))
            per_tag_errs[tag].append(rel_or_abs_err(cim, tim))
        if row_nan:
            nan_rows += 1

    extra = len(cand_data) - (len(true_data) - missing)

    print(f"\n=== {args.candidate} vs {args.true} ===")
    print(f"reference rows: {len(true_data)}  candidate rows: {len(cand_data)}  "
          f"missing_in_candidate: {missing}  extra_in_candidate: {extra}  nan_rows: {nan_rows}")
    print(f"{'tag':6s} {'n':>8s} {'max_err':>14s} {'median_err':>14s}")
    for tag in sorted(per_tag_errs, key=lambda t: (len(t), t)):
        errs = sorted(e for e in per_tag_errs[tag] if not math.isnan(e))
        if not errs:
            print(f"{tag:6s} {'0':>8s} {'all-nan':>14s} {'all-nan':>14s}")
            continue
        n = len(errs)
        med = errs[n // 2]
        print(f"{tag:6s} {n:8d} {errs[-1]:14.3e} {med:14.3e}")


if __name__ == '__main__':
    sys.exit(main())
