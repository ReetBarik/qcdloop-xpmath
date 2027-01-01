#!/usr/bin/env bash
# Run QCDLoop direct-driver mode-0 timings on a B200 node.
# Reported time is whatever the driver already prints: kernel launch + fence.
# Does not add warmup, change the driver, submit jobs, or ssh.
#
# Usage (on a B200 node, after scripts/build_b200.sh):
#   BATCH=200000 scripts/run_b200_timing.sh     # smoke; not paper results
#   scripts/run_b200_timing.sh                  # paper pass, batch 12800000
#
# Backends run one at a time: double, ff_fast, tf_fast, qf_fast, dd_fast.
set -u
set -o pipefail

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

export WORK="${WORK:-/vast/projects/pepper_hep/rbarik_qcdloop_xpmath_work}"
BUILD_DIR="${BUILD_DIR:-$WORK/build-b200}"
BATCH="${BATCH:-12800000}"
MODE=0
EXPECT_ROWS=21
CUDA_DEVICE="${CUDA_VISIBLE_DEVICES:-0}"
OUT_ROOT="${TIMING_OUT:-$WORK/b200_timing}"
if [[ "$BATCH" == "200000" ]]; then
  OUT="${OUT:-$OUT_ROOT/smoke_batch200000}"
else
  OUT="${OUT:-$OUT_ROOT/batch${BATCH}}"
fi
LOGDIR="$OUT/logs"
TABLE="$OUT/timing_table.csv"
SUMS="$OUT/kernel_time_sums.txt"

mkdir -p "$OUT" "$LOGDIR"

source /usr/share/Modules/init/bash
module use /soft/modulefiles
load_first() {
  local label="$1"
  shift
  local m
  for m in "$@"; do
    if module avail "$m" 2>&1 | grep -q "$m"; then
      module load "$m"
      echo "loaded_module $label=$m"
      return 0
    fi
  done
  echo "ERROR: no $label module found among: $*" >&2
  return 1
}
load_first gcc gcc/13.3.0 gcc/13.1.0 gcc/12.2.0 gcc/11.1.0
load_first cuda cuda/13.3.1 cuda/13.1 cuda/12.9.1

echo "hostname=$(hostname)"
echo "uname_m=$(uname -m)"
nvidia-smi --query-gpu=index,name,compute_cap,utilization.gpu,memory.used --format=csv
if [[ "$(uname -m)" != "x86_64" ]]; then
  echo "ERROR: B200 runs require x86_64" >&2
  exit 1
fi

gpu_busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^$/d' | wc -l)
if [[ "$gpu_busy" -ne 0 ]]; then
  echo "ERROR: GPU is not idle; running compute processes:" >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2
  exit 1
fi

# backend|precision|tier|exe
RUNS=(
  "double|double|native|$BUILD_DIR/boxGPU_test_direct"
  "ff_fast|ff|fast|$BUILD_DIR/boxGPU_test_direct_ff_fast"
  "tf_fast|tf|fast|$BUILD_DIR/boxGPU_test_direct_tf_fast"
  "qf_fast|qf|fast|$BUILD_DIR/boxGPU_test_direct_qf_fast"
  "dd_fast|dd|fast|$BUILD_DIR/boxGPU_test_direct_dd_fast"
)

echo "Integral,Precision,Tier,BatchSize,Time" >"$TABLE"
: >"$SUMS"

validate_timing() {
  local raw="$1"
  local rows
  rows=$(awk -F, 'NF==3 && $1 ~ /^(BIN[0-4]|B([1-9]|1[0-6]))$/ {c++} END {print c+0}' "$raw")
  if [[ "$rows" -ne "$EXPECT_ROWS" ]]; then
    echo "ROWCOUNT_FAIL $raw rows=$rows expected=$EXPECT_ROWS"
    return 1
  fi
  echo "VALIDATE_OK $raw rows=$rows"
  return 0
}

append_table() {
  local raw="$1"
  local precision="$2"
  local tier="$3"
  awk -F, -v p="$precision" -v t="$tier" '
    NF==3 && $1 ~ /^(BIN[0-4]|B([1-9]|1[0-6]))$/ {
      printf "%s,%s,%s,%s,%s\n", $1, p, t, $2, $3
    }
  ' "$raw" >>"$TABLE"
}

failed=0
echo "QCDLOOP_SHA=$QCDLOOP_SHA"
echo "BUILD_DIR=$BUILD_DIR"
echo "OUT=$OUT"
echo "BATCH=$BATCH"
echo "MODE=$MODE"
echo "CUDA_VISIBLE_DEVICES=$CUDA_DEVICE"

for spec in "${RUNS[@]}"; do
  IFS='|' read -r backend precision tier exe <<<"$spec"
  raw_out="$LOGDIR/${backend}.stdout"
  raw_err="$LOGDIR/${backend}.stderr"
  status="$LOGDIR/${backend}.status"

  echo "RUN_START $backend exe=$exe $(date -Is)"
  if [[ ! -x "$exe" ]]; then
    echo "MISSING_EXE $exe" | tee "$status"
    failed=1
    break
  fi

  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^$/d' | wc -l)
  if [[ "$busy" -ne 0 ]]; then
    echo "GPU_BUSY before $backend" | tee "$status"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
    failed=1
    break
  fi

  start=$(date +%s.%N)
  set +e
  CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$exe" "$MODE" "$BATCH" >"$raw_out" 2>"$raw_err"
  rc=$?
  set -e
  end=$(date +%s.%N)
  wall=$(python3 -c "print(f'{$end-$start:.3f}')")
  echo "RUN_END $backend exit=$rc wall_s=$wall $(date -Is)"

  if [[ $rc -ne 0 ]]; then
    echo "RUN_FAIL $backend exit=$rc wall_s=$wall" | tee "$status"
    failed=1
    break
  fi
  if ! validate_timing "$raw_out"; then
    echo "VALIDATE_FAIL $backend wall_s=$wall" | tee "$status"
    failed=1
    break
  fi

  append_table "$raw_out" "$precision" "$tier"
  sum=$(awk -F, 'NF==3 && $1 ~ /^(BIN[0-4]|B([1-9]|1[0-6]))$/ {s+=$3} END {printf "%.9f", s+0}' "$raw_out")
  echo "$backend kernel_time_sum_s=$sum wall_s=$wall" | tee -a "$SUMS"
  echo "OK $backend wall_s=$wall sum_s=$sum" >"$status"
done

echo "=== per-backend status ==="
for spec in "${RUNS[@]}"; do
  backend=${spec%%|*}
  if [[ -f "$LOGDIR/${backend}.status" ]]; then
    cat "$LOGDIR/${backend}.status"
  else
    echo "MISSING_STATUS $backend"
    failed=1
  fi
done

echo "table=$TABLE"
echo "sums=$SUMS"
echo "campaign_end=$(date -Is) failed=$failed batch=$BATCH"
exit "$failed"
