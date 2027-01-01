#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FP64 precision vs CPU quad (cpuOrig_fp128) baseline, per topology.

Eight figures: for each topology (tadpole, bubble, triangle, box) one figure for
the REAL part of coeff1 and one for the IMAGINARY part. Each is 1x5 subplots for
CPU_Orig, CPU, A100, MI250, PVC. X-axis: target integrals; Y-axis: boxplots of
precise decimal digits.

The imaginary part matters independently of the real part: branch-cut / ieps
selection bugs can leave the real part accurate while destroying the imaginary
part, so a real-only plot understates them.

Uses the same digit metric as plot_quad_accuracy.py, then caps reported
digits at 16 (FP64 meaningful precision). Plotting style matches
plot_quad_accuracy.py.

After a CSV run, precomputed data is written to
``fp64_precision_topology_plots/fp64_precision_topology_data.pkl`` (override with
``--pickle-path``). Replot without rereading CSV::

    python3 plot_fp64_precision_topology.py --from-pickle

The CSV tree defaults to ``<script dir>/raw`` but falls back to ``<script dir>``
when the topology directories sit directly beside the script (the layout under
/vast/projects/pepper_hep/qcdloop). Override with ``--raw-dir``.
"""

FP64_MAX_PRECISE_DIGITS = 16

# Fixed y-axis range so every topology/part figure is directly comparable.
Y_AXIS_MIN = 0
Y_AXIS_MAX = 17

import argparse
import array
import os
import time
from concurrent.futures import ProcessPoolExecutor
import pickle
import sys
import math
from collections import defaultdict, OrderedDict

import struct

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# NOTE: this module is intentionally self-contained -- it does NOT import
# csv_parser / plot_quad_accuracy. Those live only in the repo, while a copy of
# this script also runs from /vast next to the CSV tree. The reader and digit
# metric below are verified bit-exact against them by --self-test.

MAX_PRECISE = 106 * math.log10(2)  # matches plot_quad_accuracy.calculate_precise_digits
_UNPACK_D = struct.Struct("<d").unpack
_PACK_Q = struct.Struct("<Q").pack


def read_coeff1(path, is_hex, cat_map):
    """
    Stream a QCDLoop CSV, returning only what this plot needs:
    (integral codes, test ids, coeff1 real, coeff1 imag) as numpy arrays.

    The old path built a full ParsedRow per line (all three coefficients, the
    ms/ps lists, a char-by-char comma splitter) and materialised every row via
    readlines(). For the 21M-row box baseline that was ~35 GB of RAM and hours
    of CPU. coeff1 is the first parenthesised field on the line -- ms/ps use
    brackets -- so it can be sliced directly.

    cat_map is mutated in place so integral labels share codes across files.
    """
    # array.array rather than list: ~4x less memory per column, which matters
    # when many large files are being read concurrently.
    codes = array.array("h")
    tids = array.array("q")
    reals = array.array("d")
    imags = array.array("d")
    with open(path, "r", buffering=1 << 22) as f:
        next(f, None)  # header
        for line in f:
            try:
                a = line.index(",")
                b = line.index(",", a + 1)
                i = line.index("(", b)
                j = line.index(")", i)
                k = line.index(",", i)
                r_s = line[i + 1:k]
                m_s = line[k + 1:j]
                if is_hex:
                    r = _UNPACK_D(_PACK_Q(int(r_s, 16)))[0]
                    m = _UNPACK_D(_PACK_Q(int(m_s, 16)))[0]
                else:
                    r = float(r_s)
                    m = float(m_s)
                tid = int(line[a + 1:b])
            except (ValueError, IndexError):
                continue
            tag = line[:a]
            c = cat_map.get(tag)
            if c is None:
                c = cat_map[tag] = len(cat_map)
            codes.append(c)
            tids.append(tid)
            reals.append(r)
            imags.append(m)
    return (np.frombuffer(codes, dtype=np.int16), np.frombuffer(tids, dtype=np.int64),
            np.frombuffer(reals, dtype=np.float64), np.frombuffer(imags, dtype=np.float64))


def _read_task(task):
    """Pool worker: read one CSV. Returns its own local tag->code map; the
    parent remaps onto a canonical per-topology code space."""
    topology, key, path, is_hex = task
    cat_map = {}
    codes, tids, reals, imags = read_coeff1(path, is_hex, cat_map)
    return topology, key, (codes, tids, reals, imags), cat_map


def _remap_codes(codes, local_map, canon_map):
    """Translate worker-local integral codes into the canonical code space."""
    if not local_map:
        return codes
    lut = np.empty(max(local_map.values()) + 1, dtype=np.int16)
    for tag, local in local_map.items():
        canon = canon_map.get(tag)
        if canon is None:
            canon = canon_map[tag] = len(canon_map)
        lut[local] = canon
    return lut[codes]


def precise_digits_vec(true_v, test_v, ref_scale):
    """
    Vectorised equivalent of plot_quad_accuracy.calculate_precise_digits,
    applied elementwise. Branches are applied lowest- to highest-priority so
    the scalar function's first-match-wins ordering is preserved.
    """
    true_v = np.asarray(true_v, dtype=np.float64)
    test_v = np.asarray(test_v, dtype=np.float64)
    ref_scale = np.asarray(ref_scale, dtype=np.float64)

    err = np.abs(test_v - true_v)
    at = np.abs(true_v)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = -np.log10(err / at)                       # normal case
        out = np.where(err < at * 10.0 ** (-MAX_PRECISE), MAX_PRECISE, out)
        out = np.where(at == 0, 0.0, out)               # true == 0, err != 0
        out = np.where(err == 0, MAX_PRECISE, out)      # covers true==0 & err==0
        out = np.where(err > at, 0.0, out)              # error exceeds signal
        nz = ref_scale * 1e-30
        out = np.where((ref_scale > 0) & (at < nz) & (err < nz), MAX_PRECISE, out)
        bad = ~np.isfinite(true_v) | ~np.isfinite(err)
        out = np.where(bad, 0.0, out)
    return out

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fp64_precision_topology_plots"
)

# Cached precomputed digits (integral lists + arch_data); see save_cache / load_cache
DEFAULT_PICKLE_NAME = "fp64_precision_topology_data.pkl"
PICKLE_VERSION = 2

TOPOLOGIES = ("tadpole", "bubble", "triangle", "box")

# (part key, ParsedRow attribute, axis/title wording)
PARTS = (
    ("real", "coeff1_real", "real"),
    ("imag", "coeff1_imag", "imaginary"),
)

# Subplot order: (display label, fp64 filename under raw/<topology>/)
ARCHITECTURES = (
    ("CPU_Orig", "cpuOrig_fp64.csv"),
    ("CPU", "cpu_fp64.csv"),
    ("A100", "a100_fp64.csv"),
    ("MI250", "mi250_fp64.csv"),
    ("PVC", "pvc_fp64.csv"),
)

BASELINE_NAME = "cpuOrig_fp128.csv"


def resolve_raw_dir(explicit=None):
    """
    Locate the CSV tree containing <topology>/ subdirectories.

    Order: --raw-dir, then <script dir>/raw (repo layout), then <script dir>
    itself (topology dirs beside the script, as under /vast). Falls back to
    <script dir>/raw so the "missing file" diagnostics stay meaningful.
    """
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))

    def has_topologies(base):
        return any(os.path.isdir(os.path.join(base, t)) for t in TOPOLOGIES)

    nested = os.path.join(SCRIPT_DIR, "raw")
    if has_topologies(nested):
        return nested
    if has_topologies(SCRIPT_DIR):
        return SCRIPT_DIR
    return nested


def digits_by_integral(base, test, field, code_to_tag, cap, warn=True, ctx=""):
    """
    base/test: (codes, tids, reals, imags) tuples from read_coeff1.
    Returns { integral_label: [digits] } for the given field, capped at `cap`.
    """
    bcodes, btids, breal, bimag = base
    tcodes, ttids, treal, timag = test

    n = min(len(bcodes), len(tcodes))
    if warn and len(bcodes) != len(tcodes):
        print("    Warning: row count mismatch baseline={} fp64={}; using first {} rows.".format(
            len(bcodes), len(tcodes), n))
    if n == 0:
        return {}

    bcodes, btids = bcodes[:n], btids[:n]
    tcodes, ttids = tcodes[:n], ttids[:n]
    breal, bimag = breal[:n], bimag[:n]
    treal, timag = treal[:n], timag[:n]

    if warn:
        bad = np.flatnonzero((bcodes != tcodes) | (btids != ttids))
        if bad.size:
            first = int(bad[0])
            print("    Warning: {} row(s) mismatch Target Integral / Test ID{}; "
                  "first at index {} ({},{}) vs ({},{})".format(
                      bad.size, ctx, first,
                      code_to_tag.get(int(bcodes[first])), int(btids[first]),
                      code_to_tag.get(int(tcodes[first])), int(ttids[first])))

    true_v = bimag if field == "coeff1_imag" else breal
    test_v = timag if field == "coeff1_imag" else treal
    ref_scale = np.hypot(breal, bimag)          # |baseline coeff1|, as before

    pd = precise_digits_vec(true_v, test_v, ref_scale)
    keep = ~np.isnan(pd)                        # scalar version skipped NaN
    np.minimum(pd, cap, out=pd)

    out = {}
    for code in np.unique(bcodes):
        m = (bcodes == code) & keep
        if m.any():
            out[code_to_tag[int(code)]] = pd[m].tolist()
    return out


def arch_data_to_plain(arch_data):
    """Convert defaultdicts to plain dicts for pickle."""
    plain = {}
    for arch_label, by_int in arch_data.items():
        if isinstance(by_int, defaultdict):
            by_int = dict(by_int)
        plain[arch_label] = {k: list(v) for k, v in by_int.items()}
    return plain


def save_cache(path, all_topology_data):
    """
    all_topology_data: { topology: {"integral_list": [...], "parts": {part: arch_data}} }
    """
    payload = {
        "version": PICKLE_VERSION,
        "fp64_max_precise_digits": FP64_MAX_PRECISE_DIGITS,
        "topologies": all_topology_data,
    }
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("Wrote cache: {}".format(path))


def load_cache(path):
    with open(path, "rb") as f:
        payload = pickle.load(f)
    ver = payload.get("version")
    if ver != PICKLE_VERSION:
        raise ValueError(
            "Cache version mismatch: file has {}, this script expects {}. "
            "Caches written before the real/imag split are not readable; "
            "re-run without --from-pickle to rebuild it.".format(ver, PICKLE_VERSION)
        )
    cap = payload.get("fp64_max_precise_digits")
    if cap != FP64_MAX_PRECISE_DIGITS:
        print(
            "Warning: cache was built with fp64 cap {} but script uses {}.".format(
                cap, FP64_MAX_PRECISE_DIGITS
            )
        )
    return payload["topologies"]


def plot_topology(topology, arch_data, integral_list, part_key="real", part_word="real"):
    """
    arch_data: { arch_label: { integral: [values] } }
    part_key:  "real" | "imag"   -- used in the output filename
    part_word: wording for axis label and titles
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig, axes = plt.subplots(1, 5, figsize=(22, 5), sharey=True)
    if len(integral_list) == 0:
        print("  No integrals for {}; skipping figure.".format(topology))
        plt.close(fig)
        return

    for ax_idx, (arch_label, _) in enumerate(ARCHITECTURES):
        ax = axes[ax_idx]
        by_int = arch_data.get(arch_label, {})

        positions_with = []
        data_with = []
        positions_na = []

        for integral_idx, integral in enumerate(integral_list):
            pos = integral_idx + 1
            vals = by_int.get(integral, [])
            if vals:
                positions_with.append(pos)
                data_with.append(vals)
            else:
                positions_na.append(pos)

        if data_with:
            bp = ax.boxplot(
                data_with,
                positions=positions_with,
                patch_artist=True,
                widths=0.6,
                flierprops=dict(
                    marker="o",
                    markerfacecolor="black",
                    markersize=2,
                    linestyle="none",
                    markeredgewidth=0.3,
                ),
            )
            for patch in bp["boxes"]:
                patch.set_facecolor("yellow")
                patch.set_edgecolor("black")
            for median in bp["medians"]:
                median.set_color("red")
                median.set_linewidth(1.5)

        for pos in positions_na:
            ax.text(pos, 0.5, "N/A", ha="center", va="center", fontsize=7, color="gray", fontstyle="italic")

        ax.set_title(arch_label, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_xticks(range(1, len(integral_list) + 1))
        ax.set_xticklabels(integral_list, rotation=45, ha="right", fontsize=8)
        ax.set_xlabel("Target Integral", fontsize=9)

    axes[0].set_ylabel(
        "Precise Decimal Digits (coeff1 {})".format(part_word), fontsize=10
    )

    axes[0].set_ylim(Y_AXIS_MIN, Y_AXIS_MAX)

    legend_elements = [
        Patch(
            facecolor="yellow",
            edgecolor="black",
            label="FP64 vs cpuOrig_fp128 (coeff1 {}); digits capped at {}".format(
                part_word, FP64_MAX_PRECISE_DIGITS
            ),
        )
    ]
    fig.legend(
        handles=legend_elements,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.08),
        fontsize=9,
        frameon=True,
        fancybox=True,
        shadow=True,
    )

    fig.suptitle(
        "FP64 precision vs quad baseline — {} ({} part)\n"
        "Coeff1 {}; digit definition as plot_quad_accuracy.py, capped at {} digits".format(
            topology.capitalize(),
            part_word,
            part_word,
            FP64_MAX_PRECISE_DIGITS,
        ),
        fontsize=13,
        fontweight="bold",
        y=1.12,
    )

    plt.tight_layout()
    out_path = os.path.join(
        OUTPUT_DIR, "fp64_precision_{}_{}.png".format(topology, part_key)
    )
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print("  Saved {}".format(out_path))
    plt.close(fig)


def compute_all_from_csv(raw_dir, topologies=TOPOLOGIES, jobs=1):
    """Read CSVs, return { topology: { integral_list, parts: {part: arch_data} } }.

    Each CSV is parsed once and both digit sets are derived from the same
    arrays. With jobs > 1 all file reads are dispatched to a process pool; the
    reads are independent and I/O + parse bound, so this scales close to the
    number of files.
    """
    all_topology_data = {}
    print("CSV tree: {}".format(raw_dir))

    # ---- plan the reads ----
    tasks, present = [], {}
    for topology in topologies:
        top_dir = os.path.join(raw_dir, topology)
        base_path = os.path.join(top_dir, BASELINE_NAME)
        if not os.path.isfile(base_path):
            print("{}: missing baseline {}, skip.".format(topology, base_path))
            continue
        entries = [("__baseline__", base_path, False)]
        missing = []
        for arch_label, fp64_name in ARCHITECTURES:
            fp64_path = os.path.join(top_dir, fp64_name)
            if os.path.isfile(fp64_path):
                entries.append((arch_label, fp64_path, True))
            else:
                print("  {}: missing {}, empty subplot data.".format(topology, fp64_path))
                missing.append(arch_label)
        present[topology] = missing
        tasks.extend((topology, key, path, is_hex) for key, path, is_hex in entries)

    if not tasks:
        return all_topology_data

    # ---- read (in parallel when asked) ----
    t0 = time.time()
    raw = {t: {} for t in present}
    maps = {t: {} for t in present}
    print("\nReading {} files with {} worker(s) ...".format(len(tasks), jobs))
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for topology, key, arrays, cat_map in ex.map(_read_task, tasks):
                raw[topology][key] = arrays
                maps[topology][key] = cat_map
                print("  {:<9} {:<10} {:>10} rows".format(topology, key, len(arrays[0])))
    else:
        for task in tasks:
            topology, key, arrays, cat_map = _read_task(task)
            raw[topology][key] = arrays
            maps[topology][key] = cat_map
            print("  {:<9} {:<10} {:>10} rows".format(topology, key, len(arrays[0])))
    print("All reads done in {:.1f}s".format(time.time() - t0))

    # ---- pair against the baseline and compute digits ----
    for topology in present:
        if "__baseline__" not in raw[topology]:
            continue
        t0 = time.time()
        canon = {}
        base = list(raw[topology]["__baseline__"])
        base[0] = _remap_codes(base[0], maps[topology]["__baseline__"], canon)
        base = tuple(base)

        seen = OrderedDict()
        for c in base[0]:
            seen.setdefault(int(c), True)
        code_to_tag = {v: k for k, v in canon.items()}
        integral_list = [code_to_tag[c] for c in seen]

        parts_data = {part_key: {} for part_key, _, _ in PARTS}
        for arch_label, _ in ARCHITECTURES:
            if arch_label in present[topology]:
                for part_key, _, _ in PARTS:
                    parts_data[part_key][arch_label] = {k: [] for k in integral_list}
                continue
            test = list(raw[topology][arch_label])
            test[0] = _remap_codes(test[0], maps[topology][arch_label], canon)
            test = tuple(test)
            code_to_tag = {v: k for k, v in canon.items()}
            for idx, (part_key, field, _) in enumerate(PARTS):
                parts_data[part_key][arch_label] = digits_by_integral(
                    base, test, field, code_to_tag, FP64_MAX_PRECISE_DIGITS,
                    warn=(idx == 0), ctx=" in " + arch_label,
                )
            raw[topology][arch_label] = None

        all_topology_data[topology] = {
            "integral_list": integral_list,
            "parts": {
                part_key: arch_data_to_plain(parts_data[part_key])
                for part_key, _, _ in PARTS
            },
        }
        raw[topology] = None
        print("{}: digits computed in {:.1f}s".format(topology, time.time() - t0))

    return all_topology_data


def self_test(raw_dir, nrows=20000):
    """
    Verify the inlined reader and vectorised metric against the originals
    (csv_parser.QCDLoopCSVParser / plot_quad_accuracy.calculate_precise_digits).
    Requires those modules on sys.path; skipped with a message if absent.
    """
    try:
        from csv_parser import QCDLoopCSVParser
        from plot_quad_accuracy import calculate_precise_digits
    except ImportError as e:
        print("self-test SKIPPED (reference modules unavailable here: {})".format(e))
        return True

    import tempfile
    ok = True
    for topology in TOPOLOGIES:
        top_dir = os.path.join(raw_dir, topology)
        base_path = os.path.join(top_dir, BASELINE_NAME)
        arch_path = os.path.join(top_dir, ARCHITECTURES[0][1])
        if not (os.path.isfile(base_path) and os.path.isfile(arch_path)):
            continue

        ref_parser = QCDLoopCSVParser()
        slices = []
        for path, is_hex in ((base_path, False), (arch_path, True)):
            fd, tmp = tempfile.mkstemp(suffix=".csv")
            with os.fdopen(fd, "w") as out, open(path) as src:
                for i, line in enumerate(src):
                    if i > nrows:
                        break
                    out.write(line)
            slices.append((tmp, is_hex))

        cat_map = {}
        base = read_coeff1(slices[0][0], False, cat_map)
        test = read_coeff1(slices[1][0], True, cat_map)
        ref_base = ref_parser.parse_box_run_0(slices[0][0])
        ref_test = ref_parser.parse_box_run_1(slices[1][0])

        reader_ok = (
            len(ref_base) == len(base[0])
            and all(r.coeff1_real == x for r, x in zip(ref_base, base[2]))
            and all(r.coeff1_imag == x for r, x in zip(ref_base, base[3]))
            and all(r.coeff1_real == x for r, x in zip(ref_test, test[2]))
            and all(r.coeff1_imag == x for r, x in zip(ref_test, test[3]))
        )

        metric_ok = True
        for field in ("coeff1_real", "coeff1_imag"):
            tv = base[3] if field == "coeff1_imag" else base[2]
            sv = test[3] if field == "coeff1_imag" else test[2]
            ref_scale = np.hypot(base[2], base[3])
            got = precise_digits_vec(tv, sv, ref_scale)
            for i in range(0, len(tv), max(1, len(tv) // 500)):
                want = calculate_precise_digits(
                    float(tv[i]), abs(float(sv[i]) - float(tv[i])), ref_scale=float(ref_scale[i])
                )
                g = got[i]
                if math.isnan(g) and math.isnan(want):
                    continue
                if not math.isclose(g, want, rel_tol=1e-12, abs_tol=1e-12):
                    print("  metric mismatch {} idx {}: got {} want {}".format(field, i, g, want))
                    metric_ok = False
                    break

        for tmp, _ in slices:
            os.unlink(tmp)
        print("self-test {:<9} reader: {}  metric: {}".format(
            topology, "OK" if reader_ok else "FAIL", "OK" if metric_ok else "FAIL"))
        ok = ok and reader_ok and metric_ok
    return ok


def plot_all(all_topology_data, topologies=TOPOLOGIES):
    for topology in topologies:
        if topology not in all_topology_data:
            continue
        payload = all_topology_data[topology]
        for part_key, _, part_word in PARTS:
            print("\nPlotting {} ({} part) ...".format(topology, part_word))
            plot_topology(
                topology,
                payload["parts"][part_key],
                payload["integral_list"],
                part_key=part_key,
                part_word=part_word,
            )


def main():
    ap = argparse.ArgumentParser(
        description="FP64 precision boxplots vs cpuOrig_fp128; cache precomputed digits in a pickle."
    )
    ap.add_argument(
        "--pickle-path",
        default=os.path.join(OUTPUT_DIR, DEFAULT_PICKLE_NAME),
        help="Path for pickle cache (default: under fp64_precision_topology_plots/)",
    )
    ap.add_argument(
        "--raw-dir",
        default=None,
        help="Directory containing <topology>/ CSV subdirs "
             "(default: <script dir>/raw, else <script dir>)",
    )
    ap.add_argument(
        "--jobs", "-j",
        type=int,
        default=min(24, (os.cpu_count() or 4)),
        help="Parallel file readers (default: min(24, cpu count); 1 = serial)",
    )
    ap.add_argument(
        "--topology",
        action="append",
        choices=list(TOPOLOGIES),
        help="Restrict to one topology (repeatable); default all",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Verify the inlined reader/metric against csv_parser + "
             "plot_quad_accuracy on a small slice, then exit",
    )
    ap.add_argument(
        "--from-pickle",
        action="store_true",
        help="Load data from pickle only (no CSV read); use after a full run created the cache.",
    )
    ap.add_argument(
        "--no-save-pickle",
        action="store_true",
        help="When reading CSVs, do not write the pickle file.",
    )
    args = ap.parse_args()

    print("=" * 70)
    print("FP64 vs cpuOrig_fp128 baseline — coeff1 real AND imaginary, by topology")
    print("Digit metric: calculate_precise_digits semantics (vectorised; see --self-test)")
    print("=" * 70)

    if args.self_test:
        sys.exit(0 if self_test(resolve_raw_dir(args.raw_dir)) else 1)

    if args.from_pickle:
        if not os.path.isfile(args.pickle_path):
            print("Error: --from-pickle but file not found: {}".format(args.pickle_path))
            sys.exit(1)
        print("Loading cache from {}".format(args.pickle_path))
        all_topology_data = load_cache(args.pickle_path)
    else:
        all_topology_data = compute_all_from_csv(
            resolve_raw_dir(args.raw_dir),
            topologies=tuple(args.topology or TOPOLOGIES),
            jobs=max(1, args.jobs),
        )
        if not args.no_save_pickle and all_topology_data:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            save_cache(args.pickle_path, all_topology_data)

    plot_all(all_topology_data, topologies=tuple(args.topology or TOPOLOGIES))

    print("\n" + "=" * 70)
    print("Done. Output directory: {}".format(OUTPUT_DIR))
    if not args.from_pickle and not args.no_save_pickle and all_topology_data:
        print("Cache: {}".format(args.pickle_path))
    print("=" * 70)


if __name__ == "__main__":
    main()
