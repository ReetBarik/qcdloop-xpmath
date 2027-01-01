#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare CPU math-overhead proxies with 12.8M GPU slowdowns.

Rebuilds the curated comparison from:
  - results/CPU/timing/timing_mode0_100000.csv
  - results/B300/timing/timing_12800000.csv
  - results/B200/timing/timing_12800000.csv
  - results/B300/peak/peak.stdout and results/B200/peak/peak.stdout
  - results/fp_skew_gap/cuobjdump_summary.csv
  - results/fp_skew_gap/ncu_compact_summary.csv

Writes the comparison tables under results/fp_skew_gap/.
Raw Nsight reports, cuobjdump SASS dumps, and campaign logs stay under $WORK.

Python 3.6 compatible.

    python3 analysis/analyze_fp_skew_gap.py
"""
from __future__ import print_function

import argparse
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)

INTEGRALS = [
    "BIN0", "BIN1", "BIN2", "BIN3", "BIN4",
    "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8",
    "B9", "B10", "B11", "B12", "B13", "B14", "B15", "B16",
]
BIN_SET = set(["BIN0", "BIN1", "BIN2", "BIN3", "BIN4"])
B_SET = set(["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8",
             "B9", "B10", "B11", "B12", "B13", "B14", "B15", "B16"])
BACKENDS = [
    ("double", "double"),
    ("ff_fast", "ff"),
    ("tf_fast", "tf"),
    ("qf_fast", "qf"),
    ("dd_fast", "dd"),
]
XP_BACKENDS = ["ff_fast", "tf_fast", "qf_fast", "dd_fast"]
FP32_BACKENDS = set(["ff_fast", "tf_fast", "qf_fast"])


class TableError(Exception):
    pass


def load_timing_table(path, expected_batch=None):
    if not os.path.isfile(path):
        raise TableError("missing table: {}".format(path))
    times = {}
    with open(path) as handle:
        reader = csv.DictReader(handle)
        required = ["Integral", "Precision", "Time"]
        for col in required:
            if col not in (reader.fieldnames or []):
                raise TableError("{} missing column {}".format(path, col))
        for i, row in enumerate(reader, 2):
            integral = row["Integral"]
            precision = row["Precision"]
            try:
                time = float(row["Time"])
            except (TypeError, ValueError):
                raise TableError("{} line {}: bad Time".format(path, i))
            if expected_batch is not None and "BatchSize" in row:
                batch = int(row["BatchSize"])
                if batch != expected_batch:
                    raise TableError(
                        "{} line {}: BatchSize {}, expected {}".format(
                            path, i, batch, expected_batch))
            times[(integral, precision)] = time
    missing = [
        "{} / {}".format(integral, precision)
        for integral in INTEGRALS
        for _, precision in BACKENDS
        if (integral, precision) not in times
    ]
    if missing:
        raise TableError("{} missing pairs: {}".format(path, ", ".join(missing)))
    return times


def parse_peak_stdout(path):
    if not os.path.isfile(path):
        return None
    vals = {}
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if "=" in line:
                key, value = line.split("=", 1)
                vals[key] = value
    needed = [
        "achieved_fp32_tflops",
        "achieved_fp64_tflops",
        "achieved_fp32_over_fp64",
    ]
    if not all(k in vals for k in needed):
        return None
    return {
        "fp32_tflops": float(vals["achieved_fp32_tflops"]),
        "fp64_tflops": float(vals["achieved_fp64_tflops"]),
        "ratio": float(vals["achieved_fp32_over_fp64"]),
        "device": vals.get("device", ""),
        "cc": vals.get("cc", ""),
    }


def load_csv_rows(path):
    if not os.path.isfile(path):
        return []
    with open(path) as handle:
        return list(csv.DictReader(handle))


def net_time(times, precision, integrals):
    return sum(times[(integral, precision)] for integral in integrals)


def slowdown(times, precision, integrals):
    den = net_time(times, "double", integrals)
    num = net_time(times, precision, integrals)
    return num / den


def predicted_gpu_slowdown(cpu_slowdown, backend, ratio):
    if backend in FP32_BACKENDS:
        if ratio is None or ratio == 0:
            return None
        return cpu_slowdown / ratio
    return cpu_slowdown


def fmt(value, digits=4):
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return "{:.{}g}".format(value, digits + 2)
    return str(value)


def write_csv(path, fieldnames, rows):
    with open(path, "w") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu-table",
        default=os.path.join(REPO_ROOT, "results", "CPU", "timing",
                             "timing_mode0_100000.csv"),
        help="CPU mode-0 table",
    )
    parser.add_argument(
        "--b300-table",
        default=os.path.join(REPO_ROOT, "results", "B300", "timing",
                             "timing_12800000.csv"),
    )
    parser.add_argument(
        "--b200-table",
        default=os.path.join(REPO_ROOT, "results", "B200", "timing",
                             "timing_12800000.csv"),
    )
    parser.add_argument(
        "--b300-peak",
        default=os.path.join(REPO_ROOT, "results", "B300", "peak", "peak.stdout"),
    )
    parser.add_argument(
        "--b200-peak",
        default=os.path.join(REPO_ROOT, "results", "B200", "peak", "peak.stdout"),
    )
    parser.add_argument(
        "--cuobjdump-summary",
        default=os.path.join(REPO_ROOT, "results", "fp_skew_gap",
                             "cuobjdump_summary.csv"),
    )
    parser.add_argument(
        "--ncu-compact",
        default=os.path.join(REPO_ROOT, "results", "fp_skew_gap",
                             "ncu_compact_summary.csv"),
    )
    parser.add_argument(
        "--out",
        default=os.path.join(REPO_ROOT, "results", "fp_skew_gap"),
    )
    args = parser.parse_args(argv)

    cpu_table = args.cpu_table
    out = args.out
    os.makedirs(out, exist_ok=True)

    cpu = load_timing_table(cpu_table, expected_batch=100000)
    gpu_tables = {}
    gpu_tables["B300"] = load_timing_table(args.b300_table, expected_batch=12800000)
    gpu_tables["B200"] = load_timing_table(args.b200_table, expected_batch=12800000)

    peaks = {
        "B300": parse_peak_stdout(args.b300_peak),
        "B200": parse_peak_stdout(args.b200_peak),
    }
    cuobj = load_csv_rows(args.cuobjdump_summary)
    ncu_compact_rows = load_csv_rows(args.ncu_compact)

    groups = [
        ("all21", INTEGRALS),
        ("BIN0-BIN4", [i for i in INTEGRALS if i in BIN_SET]),
        ("B1-B16", [i for i in INTEGRALS if i in B_SET]),
    ]

    comparison = []
    per_integral = []
    for gpu, gpu_times in gpu_tables.items():
        peak = peaks.get(gpu)
        ratio = peak["ratio"] if peak else None
        for group_name, integrals in groups:
            for backend, precision in BACKENDS:
                if backend == "double":
                    continue
                cpu_s = slowdown(cpu, precision, integrals)
                gpu_s = slowdown(gpu_times, precision, integrals)
                pred = predicted_gpu_slowdown(cpu_s, backend, ratio)
                gap = (gpu_s / pred) if (pred not in (None, 0)) else None
                comparison.append({
                    "gpu": gpu,
                    "group": group_name,
                    "backend": backend,
                    "cpu_slowdown_vs_double": cpu_s,
                    "gpu_slowdown_vs_double": gpu_s,
                    "achieved_fp32_over_fp64": ratio if ratio is not None else "",
                    "predicted_gpu_slowdown": pred if pred is not None else "",
                    "measured_over_predicted": gap if gap is not None else "",
                    "cpu_net_s": net_time(cpu, precision, integrals),
                    "gpu_net_s": net_time(gpu_times, precision, integrals),
                    "cpu_double_net_s": net_time(cpu, "double", integrals),
                    "gpu_double_net_s": net_time(gpu_times, "double", integrals),
                })
        for integral in INTEGRALS:
            for backend, precision in BACKENDS:
                if backend == "double":
                    continue
                cpu_s = cpu[(integral, precision)] / cpu[(integral, "double")]
                gpu_s = gpu_times[(integral, precision)] / gpu_times[(integral, "double")]
                pred = predicted_gpu_slowdown(cpu_s, backend, ratio)
                gap = (gpu_s / pred) if (pred not in (None, 0)) else None
                per_integral.append({
                    "gpu": gpu,
                    "integral": integral,
                    "backend": backend,
                    "cpu_slowdown_vs_double": cpu_s,
                    "gpu_slowdown_vs_double": gpu_s,
                    "achieved_fp32_over_fp64": ratio if ratio is not None else "",
                    "predicted_gpu_slowdown": pred if pred is not None else "",
                    "measured_over_predicted": gap if gap is not None else "",
                    "cpu_time_s": cpu[(integral, precision)],
                    "gpu_time_s": gpu_times[(integral, precision)],
                    "cpu_double_s": cpu[(integral, "double")],
                    "gpu_double_s": gpu_times[(integral, "double")],
                })

    abs_rows = []
    for gpu, gpu_times in gpu_tables.items():
        for group_name, integrals in groups:
            row = {"gpu": gpu, "group": group_name}
            for backend, precision in BACKENDS:
                row[backend + "_net_s"] = net_time(gpu_times, precision, integrals)
            abs_rows.append(row)

    comparison_path = os.path.join(out, "predicted_vs_measured.csv")
    write_csv(
        comparison_path,
        [
            "gpu", "group", "backend",
            "cpu_slowdown_vs_double", "gpu_slowdown_vs_double",
            "achieved_fp32_over_fp64", "predicted_gpu_slowdown",
            "measured_over_predicted",
            "cpu_net_s", "gpu_net_s", "cpu_double_net_s", "gpu_double_net_s",
        ],
        comparison,
    )
    per_path = os.path.join(out, "predicted_vs_measured_per_integral.csv")
    write_csv(
        per_path,
        [
            "gpu", "integral", "backend",
            "cpu_slowdown_vs_double", "gpu_slowdown_vs_double",
            "achieved_fp32_over_fp64", "predicted_gpu_slowdown",
            "measured_over_predicted",
            "cpu_time_s", "gpu_time_s", "cpu_double_s", "gpu_double_s",
        ],
        per_integral,
    )
    abs_path = os.path.join(out, "gpu_absolute_times.csv")
    write_csv(
        abs_path,
        ["gpu", "group"] + [b[0] + "_net_s" for b in BACKENDS],
        abs_rows,
    )

    notes_path = os.path.join(out, "analysis_notes.txt")
    with open(notes_path, "w") as handle:
        handle.write("cpu_table={}\n".format(cpu_table))
        handle.write("b300_table={}\n".format(args.b300_table))
        handle.write("b200_table={}\n".format(args.b200_table))
        for gpu in ("B300", "B200"):
            peak = peaks[gpu]
            if peak is None:
                handle.write("peak_{}=MISSING\n".format(gpu))
            else:
                handle.write(
                    "peak_{} fp32={} fp64={} ratio={}\n".format(
                        gpu, peak["fp32_tflops"], peak["fp64_tflops"],
                        peak["ratio"]))
        handle.write("cuobjdump_rows={}\n".format(len(cuobj)))
        handle.write("ncu_compact_rows={}\n".format(len(ncu_compact_rows)))
        handle.write("\n# predicted vs measured, net times\n")
        for row in comparison:
            handle.write(
                "{gpu} {group} {backend} cpu_s={cpu} gpu_s={gpu_s} "
                "ratio={ratio} pred={pred} meas/pred={gap}\n".format(
                    gpu=row["gpu"],
                    group=row["group"],
                    backend=row["backend"],
                    cpu=fmt(row["cpu_slowdown_vs_double"]),
                    gpu_s=fmt(row["gpu_slowdown_vs_double"]),
                    ratio=fmt(row["achieved_fp32_over_fp64"])
                    if row["achieved_fp32_over_fp64"] != "" else "MISSING",
                    pred=fmt(row["predicted_gpu_slowdown"])
                    if row["predicted_gpu_slowdown"] != "" else "MISSING",
                    gap=fmt(row["measured_over_predicted"])
                    if row["measured_over_predicted"] != "" else "MISSING",
                )
            )
        handle.write("\n# GPU absolute 12.8M net times\n")
        for row in abs_rows:
            handle.write(
                "{gpu} {group} double={d} ff_fast={ff} tf_fast={tf} "
                "qf_fast={qf} dd_fast={dd}\n".format(
                    gpu=row["gpu"],
                    group=row["group"],
                    d=fmt(row["double_net_s"]),
                    ff=fmt(row["ff_fast_net_s"]),
                    tf=fmt(row["tf_fast_net_s"]),
                    qf=fmt(row["qf_fast_net_s"]),
                    dd=fmt(row["dd_fast_net_s"]),
                )
            )
        if cuobj:
            handle.write("\n# cuobjdump summary\n")
            for row in cuobj:
                handle.write("{}\n".format(row))
        if os.path.isfile(args.ncu_compact):
            handle.write("\n# ncu compact summary\n")
            with open(args.ncu_compact) as ncu_handle:
                handle.write(ncu_handle.read())

    print("comparison={}".format(comparison_path))
    print("per_integral={}".format(per_path))
    print("absolute={}".format(abs_path))
    print("notes={}".format(notes_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
