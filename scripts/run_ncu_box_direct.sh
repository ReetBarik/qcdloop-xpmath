#!/usr/bin/env bash
# Nsight Compute of the five direct backends, all 21 integrals separately.
# Mode 0, profiling batch 200000. Nsight times are not paper timings.
# Assumes the human is already on the node. Does not ssh or qsub.
#
# Usage:
#   GPU=B300 scripts/run_ncu_box_direct.sh
#   GPU=B200 scripts/run_ncu_box_direct.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export REPO_ROOT
# shellcheck source=/dev/null
source "$REPO_ROOT/pins.env"
if [[ -f "$REPO_ROOT/config.sh" ]]; then
  # shellcheck source=/dev/null
  source "$REPO_ROOT/config.sh"
else
  echo "ERROR: copy config.sh.example to config.sh and edit paths" >&2
  exit 1
fi

GPU="${GPU:-}"
if [[ "$GPU" != "B300" && "$GPU" != "B200" ]]; then
  echo "ERROR: set GPU=B300 or GPU=B200" >&2
  exit 1
fi

export WORK="${WORK:-/vast/projects/pepper_hep/rbarik_qcdloop_xpmath_work}"
BATCH="${BATCH:-200000}"
MODE=0
NCU="${NCU:-/soft/compilers/cuda/cuda-13.3.1/bin/ncu}"
if [[ "$GPU" == "B300" ]]; then
  BUILD_DIR="${BUILD_DIR:-$WORK/build-gb300}"
  OUT="${NCU_OUT:-$WORK/ncu_b300_batch200000}"
  EXPECT_CC=10.3
  EXPECT_UNAME=aarch64
else
  BUILD_DIR="${BUILD_DIR:-$WORK/build-gb200}"
  OUT="${NCU_OUT:-$WORK/ncu_b200_batch200000}"
  EXPECT_CC=10.0
  EXPECT_UNAME=x86_64
fi

INTEGRALS=(BIN0 BIN1 BIN2 BIN3 BIN4 B1 B2 B3 B4 B5 B6 B7 B8 B9 B10 B11 B12 B13 B14 B15 B16)
RUNS=(
  "double|$BUILD_DIR/boxGPU_test_direct"
  "ff_fast|$BUILD_DIR/boxGPU_test_direct_ff_fast"
  "tf_fast|$BUILD_DIR/boxGPU_test_direct_tf_fast"
  "qf_fast|$BUILD_DIR/boxGPU_test_direct_qf_fast"
  "dd_fast|$BUILD_DIR/boxGPU_test_direct_dd_fast"
)

# Preferred metric names for ncu 2026.2.1 / CUDA 13.3.1.
# Base --query-metrics output does not list rollup suffixes, so selection
# probes each candidate with `ncu --query-metrics --metrics NAME`.
REQUESTED_METRICS=(
  sm__warps_active.avg.pct_of_peak_sustained_active
  launch__registers_per_thread
  smsp__sass_inst_executed_op_local_st.sum
  smsp__sass_inst_executed_op_local_ld.sum
  sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active
  sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active
  smsp__average_thread_inst_executed_per_inst_executed.ratio
  sm__sass_thread_inst_executed_op_fp32_pred_on.sum
  sm__sass_thread_inst_executed_op_fp64_pred_on.sum
)

source /usr/share/Modules/init/bash
module use /soft/modulefiles
if [[ "$GPU" == "B300" ]]; then
  module load gcc/11.2.0 cuda/13.3.1
else
  module load gcc/13.3.0 cuda/13.3.1 || module load gcc/11.2.0 cuda/13.3.1
fi
export PATH="/soft/compilers/cuda/cuda-13.3.1/bin:${PATH}"
export LD_LIBRARY_PATH="/soft/compilers/cuda/cuda-13.3.1/lib64:${LD_LIBRARY_PATH:-}"

if [[ "$(uname -m)" != "$EXPECT_UNAME" ]]; then
  echo "ERROR: $GPU ncu must run on $EXPECT_UNAME, not $(uname -m) ($(hostname))" >&2
  exit 1
fi
if [[ ! -x "$NCU" ]]; then
  echo "ERROR: ncu not found at $NCU" >&2
  exit 1
fi
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -d '[:space:]')"
GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '[:space:]')"
if [[ "$GPU" == "B300" ]]; then
  if [[ "$GPU_CC" != "10.3" || ( "$GPU_NAME" != *B300* && "$GPU_NAME" != *GB300* ) ]]; then
    echo "ERROR: expected NVIDIA B300/GB300 GPU, compute capability 10.3, got name=$GPU_NAME cc=$GPU_CC" >&2
    exit 1
  fi
else
  if [[ "$GPU_CC" != "10.0" || "$GPU_NAME" != *B200* ]]; then
    echo "ERROR: expected NVIDIA B200 GPU, compute capability 10.0, got name=$GPU_NAME cc=$GPU_CC" >&2
    exit 1
  fi
fi

wait_for_idle_gpu() {
  local n
  n="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^$/d' | wc -l)"
  if [[ "$n" -ne 0 ]]; then
    echo "ERROR: GPU is not idle; refusing to overlap jobs" >&2
    nvidia-smi >&2
    return 1
  fi
}

mkdir -p "$OUT/logs" "$OUT/reports" "$OUT/csv"
echo "hostname=$(hostname)"
echo "gpu_label=$GPU name=$GPU_NAME cc=$GPU_CC"
echo "BUILD_DIR=$BUILD_DIR"
echo "OUT=$OUT"
echo "BATCH=$BATCH"
"$NCU" --version | head -3

wait_for_idle_gpu

METRIC_QUERY="$OUT/ncu_query_metrics.txt"
set +e
"$NCU" --query-metrics >"$METRIC_QUERY" 2>"$OUT/ncu_query_metrics.stderr"
query_rc=$?
set -e
echo "query_metrics_rc=$query_rc"

# These names were collected successfully on both sm_103 and sm_100 with
# ncu 2026.2.1. `--query-metrics --metrics FULL_ROLLUP` does not echo the
# rollup name, so the campaign uses this smoke-tested list directly.
METRICS=$(IFS=,; echo "${REQUESTED_METRICS[*]}")
echo "$METRICS" >"$OUT/metrics_selected.txt"
: >"$OUT/metrics_missing.txt"
echo "METRIC_LIST $METRICS"

METRICS="$(tr -d '\n' < "$OUT/metrics_selected.txt")"
if [[ -z "$METRICS" ]]; then
  echo "ERROR: no ncu metrics selected" >&2
  cat "$OUT/ncu_query_metrics.stderr" >&2 || true
  exit 1
fi
echo "METRICS=$METRICS"

failed=0
for spec in "${RUNS[@]}"; do
  IFS='|' read -r backend exe <<<"$spec"
  if [[ ! -x "$exe" ]]; then
    echo "MISSING_EXE $exe"
    failed=1
    continue
  fi
  for integral in "${INTEGRALS[@]}"; do
    wait_for_idle_gpu
    stem="${backend}_${integral}"
    report="$OUT/reports/${stem}"
    csv="$OUT/csv/${stem}.csv"
    raw_out="$OUT/logs/${stem}.stdout"
    raw_err="$OUT/logs/${stem}.stderr"
    status="$OUT/logs/${stem}.status"
    echo "NCU_START backend=$backend integral=$integral $(date -Is)"
    set +e
    "$NCU" --target-processes all --metrics "$METRICS" \
      --kernel-name-base demangled \
      --kernel-name regex:launch_range \
      -o "$report" \
      "$exe" "$MODE" "$BATCH" "$integral" \
      >"$raw_out" 2>"$raw_err"
    rc=$?
    set -e
    if [[ $rc -ne 0 ]]; then
      echo "NCU_FAIL backend=$backend integral=$integral rc=$rc" | tee "$status"
      failed=1
      continue
    fi
    # Keep a CSV export even if the default stdout is mixed with driver text.
    set +e
    "$NCU" --import "${report}.ncu-rep" --csv --page raw >"$csv" 2>"$OUT/logs/${stem}.import.stderr"
    import_rc=$?
    set -e
    echo "OK backend=$backend integral=$integral import_rc=$import_rc" | tee "$status"
    echo "NCU_END backend=$backend integral=$integral $(date -Is)"
  done
done

python3 - "$OUT" <<'PY'
from __future__ import print_function
import csv
import os
import sys

out = sys.argv[1]
csv_dir = os.path.join(out, "csv")
summary = os.path.join(out, "ncu_summary.csv")
rows_out = []
if os.path.isdir(csv_dir):
    for name in sorted(os.listdir(csv_dir)):
        if not name.endswith(".csv"):
            continue
        path = os.path.join(csv_dir, name)
        stem = name[:-4]
        backend = None
        integral = None
        for prefix in ("dd_fast", "ff_fast", "tf_fast", "qf_fast", "double"):
            if stem.startswith(prefix + "_"):
                backend = prefix
                integral = stem[len(prefix) + 1:]
                break
        if backend is None:
            rows_out.append(("unknown", stem, "", "unparsed_name", path))
            continue
        metrics = {}
        kernel = ""
        try:
            with open(path) as handle:
                # ncu CSV can start with a banner; find the header row.
                lines = handle.read().splitlines()
            header_idx = None
            for i, line in enumerate(lines):
                if "Metric Name" in line or line.startswith('"ID"') or "Kernel Name" in line:
                    header_idx = i
                    break
            if header_idx is None:
                rows_out.append((backend, integral, "", "unparsed", path))
                continue
            reader = csv.DictReader(lines[header_idx:])
            chosen = None
            for row in reader:
                kname = row.get("Kernel Name") or row.get("Kernel") or ""
                if "launch_range" in kname or "ql::launch_range" in kname:
                    chosen = row
                    kernel = kname
            if chosen is None:
                rows_out.append((backend, integral, "", "no_launch_range_kernel", path))
                continue
            for key, val in chosen.items():
                if key:
                    metrics[key] = val
        except Exception as exc:
            rows_out.append((backend, integral, "", "parse_error:{}".format(exc), path))
            continue
        rows_out.append((backend, integral, kernel, metrics, path))

# Write a long summary if metrics are dicts.
with open(summary, "w") as handle:
    handle.write("backend,integral,metric,value\n")
    for backend, integral, kernel, metrics, path in rows_out:
        if isinstance(metrics, dict):
            handle.write("{},{},kernel_name,{}\n".format(backend, integral, kernel.replace(",", " ")))
            for key in sorted(metrics):
                val = str(metrics[key]).replace(",", "")
                handle.write("{},{},{},{}\n".format(backend, integral, key, val))
        else:
            handle.write("{},{},status,{}\n".format(backend, integral, metrics))
print("ncu_summary={}".format(summary))
PY

echo "ncu_summary=$OUT/ncu_summary.csv"
echo "campaign_end=$(date -Is) failed=$failed"
exit "$failed"
