#!/usr/bin/env bash
# Run B300 direct-driver timing: smoke at 200k, then one 12.8M paper pass.
# Mode 0, one backend at a time, no warmup, no driver changes.
# Writes raw outputs under $WORK/b300_timing. Does not submit jobs or ssh.
#
# Usage (after scripts/build_b300.sh, on the B300 node):
#   scripts/run_b300_timing.sh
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

export MACHINE=b300
export WORK="${WORK:-/vast/projects/pepper_hep/rbarik_qcdloop_xpmath_work}"
BUILD_DIR="${BUILD_DIR:-$WORK/build-b300}"
OUT="${TIMING_OUT:-$WORK/b300_timing}"
SMOKE_BATCH="${SMOKE_BATCH:-200000}"
PAPER_BATCH="${PAPER_BATCH:-12800000}"
EXPECT_ROWS=21

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "ERROR: B300 timing must run on aarch64, not $(uname -m) ($(hostname))" >&2
  exit 1
fi
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -d '[:space:]')"
GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '[:space:]')"
# JLSE nvidia-smi currently reports this B300 GPU as "NVIDIA GB300".
if [[ "$GPU_CC" != "10.3" || ( "$GPU_NAME" != *B300* && "$GPU_NAME" != *GB300* ) ]]; then
  echo "ERROR: expected NVIDIA B300 GPU, compute capability 10.3, got name=$GPU_NAME cc=$GPU_CC" >&2
  exit 1
fi

source /usr/share/Modules/init/bash
module use /soft/modulefiles
module load gcc/11.2.0 cuda/13.3.1
export LD_LIBRARY_PATH="/soft/compilers/cuda/cuda-13.3.1/lib64:${LD_LIBRARY_PATH:-}"

mkdir -p "$OUT/smoke" "$OUT/paper" "$OUT/logs"

# backend_id|precision|tier|exe
RUNS=(
  "double|double|direct|$BUILD_DIR/boxGPU_test_direct"
  "ff_fast|ff|fast|$BUILD_DIR/boxGPU_test_direct_ff_fast"
  "tf_fast|tf|fast|$BUILD_DIR/boxGPU_test_direct_tf_fast"
  "qf_fast|qf|fast|$BUILD_DIR/boxGPU_test_direct_qf_fast"
  "dd_fast|dd|fast|$BUILD_DIR/boxGPU_test_direct_dd_fast"
)

wait_for_idle_gpu() {
  local n
  n="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^$/d' | wc -l)"
  if [[ "$n" -ne 0 ]]; then
    echo "ERROR: GPU is not idle; refusing to overlap jobs" >&2
    nvidia-smi >&2
    return 1
  fi
}

count_timing_rows() {
  local raw="$1"
  awk -F, '
    $1 ~ /^(BIN[0-4]|B([1-9]|1[0-6]))$/ && NF==3 { n++ }
    END { print n+0 }
  ' "$raw"
}

run_one() {
  local pass="$1"
  local batch="$2"
  local backend="$3"
  local precision="$4"
  local tier="$5"
  local exe="$6"
  local raw_out="$OUT/$pass/${backend}.stdout"
  local raw_err="$OUT/$pass/${backend}.stderr"
  local status="$OUT/$pass/${backend}.status"
  local rows rc start end wall

  wait_for_idle_gpu
  echo "RUN_START pass=$pass backend=$backend batch=$batch exe=$exe $(date -Is)"
  if [[ ! -x "$exe" ]]; then
    echo "MISSING_EXE $exe" | tee "$status"
    return 1
  fi

  start=$(date +%s.%N)
  set +e
  "$exe" 0 "$batch" >"$raw_out" 2>"$raw_err"
  rc=$?
  set -e
  end=$(date +%s.%N)
  wall=$(python3 -c "print(f'{$end-$start:.3f}')")
  echo "RUN_END pass=$pass backend=$backend exit=$rc wall_s=$wall $(date -Is)"

  if [[ $rc -ne 0 ]]; then
    echo "RUN_FAIL $backend exit=$rc wall_s=$wall" | tee "$status"
    return 1
  fi
  rows=$(count_timing_rows "$raw_out")
  if [[ "$rows" -ne "$EXPECT_ROWS" ]]; then
    echo "ROWCOUNT_FAIL $backend rows=$rows expected=$EXPECT_ROWS" | tee "$status"
    return 1
  fi
  echo "OK $backend rows=$rows wall_s=$wall" | tee "$status"
}

write_table() {
  local pass="$1"
  local batch="$2"
  local table="$3"
  local spec backend precision tier raw integral bs time
  echo "Integral,Precision,Tier,BatchSize,Time" >"$table"
  for spec in "${RUNS[@]}"; do
    IFS='|' read -r backend precision tier _ <<<"$spec"
    raw="$OUT/$pass/${backend}.stdout"
    while IFS=, read -r integral bs time; do
      [[ "$integral" =~ ^(BIN[0-4]|B([1-9]|1[0-6]))$ ]] || continue
      echo "$integral,$precision,$tier,$bs,$time" >>"$table"
    done <"$raw"
  done
}

sum_kernel_times() {
  local table="$1"
  awk -F, '
    NR==1 { next }
    { sum[$2 FS $3] += $5 }
    END {
      for (k in sum) printf "%s %.9f\n", k, sum[k]
    }
  ' "$table" | sort
}

echo "hostname=$(hostname)"
echo "gpu=$GPU_NAME compute_cap=$GPU_CC"
echo "QCDLOOP_SHA=$QCDLOOP_SHA"
echo "BUILD_DIR=$BUILD_DIR"
echo "OUT=$OUT"

failed=0
echo "=== smoke mode 0 batch $SMOKE_BATCH ==="
for spec in "${RUNS[@]}"; do
  IFS='|' read -r backend precision tier exe <<<"$spec"
  if ! run_one smoke "$SMOKE_BATCH" "$backend" "$precision" "$tier" "$exe"; then
    failed=1
    break
  fi
done
if [[ "$failed" -ne 0 ]]; then
  echo "SMOKE_FAIL"
  exit 1
fi
write_table smoke "$SMOKE_BATCH" "$OUT/smoke_timing.csv"
echo "SMOKE_OK table=$OUT/smoke_timing.csv"
echo "NOTE: smoke times are not paper results"

echo "=== paper mode 0 batch $PAPER_BATCH ==="
for spec in "${RUNS[@]}"; do
  IFS='|' read -r backend precision tier exe <<<"$spec"
  if ! run_one paper "$PAPER_BATCH" "$backend" "$precision" "$tier" "$exe"; then
    failed=1
    break
  fi
done
if [[ "$failed" -ne 0 ]]; then
  echo "PAPER_FAIL"
  exit 1
fi

PAPER_TABLE="$OUT/timing_12800000.csv"
write_table paper "$PAPER_BATCH" "$PAPER_TABLE"
echo "PAPER_OK table=$PAPER_TABLE"
echo "=== kernel-time sums (seconds) ==="
sum_kernel_times "$PAPER_TABLE" | tee "$OUT/kernel_time_sums.txt"
echo "campaign_end=$(date -Is)"
