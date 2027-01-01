#!/usr/bin/env bash
# CPU Serial mode-0 timing for the FP-skew gap study.
# Direct drivers only: double, ff_fast, tf_fast, qf_fast, dd_fast.
# Records the Time value the driver already prints. One backend at a time.
# Does not submit jobs or ssh. Does not change the driver or warmup.
#
# Usage (login node):
#   scripts/run_cpu_timing_mode0.sh
#
# Defaults: mode 0, batch 100000, Serial binaries in $WORK/build-cpu.
# Writes raw outputs and the table under $WORK/cpu_timing_mode0_100k/.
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

source /usr/share/Modules/init/bash
module use /soft/modulefiles
module load gcc/13.3.0

BUILD_DIR="${BUILD_DIR:-$WORK/build-cpu}"
OUT="${CPU_TIMING_OUT:-$WORK/cpu_timing_mode0_100k}"
BATCH="${BATCH:-100000}"
MODE=0
EXPECT_ROWS=21
TABLE="$OUT/timing_mode0_${BATCH}.csv"
SUMS="$OUT/kernel_time_sums.txt"
LOGDIR="$OUT/logs"

mkdir -p "$OUT" "$LOGDIR"

# backend|precision|tier|exe
RUNS=(
  "double|double|direct|$BUILD_DIR/boxGPU_test_direct"
  "ff_fast|ff|fast|$BUILD_DIR/boxGPU_test_direct_ff_fast"
  "tf_fast|tf|fast|$BUILD_DIR/boxGPU_test_direct_tf_fast"
  "qf_fast|qf|fast|$BUILD_DIR/boxGPU_test_direct_qf_fast"
  "dd_fast|dd|fast|$BUILD_DIR/boxGPU_test_direct_dd_fast"
)

count_timing_rows() {
  local raw="$1"
  awk -F, '
    $1 ~ /^(BIN[0-4]|B([1-9]|1[0-6]))$/ && NF==3 { n++ }
    END { print n+0 }
  ' "$raw"
}

echo "hostname=$(hostname)"
echo "uname=$(uname -m)"
echo "QCDLOOP_SHA=$QCDLOOP_SHA"
echo "BUILD_DIR=$BUILD_DIR"
echo "OUT=$OUT"
echo "BATCH=$BATCH"
echo "MODE=$MODE"
echo "compiler=$(which g++)  $(g++ --version | head -1)"
echo "campaign_start=$(date -Is)"

failed=0
for spec in "${RUNS[@]}"; do
  IFS='|' read -r backend precision tier exe <<<"$spec"
  raw_out="$LOGDIR/${backend}.stdout"
  raw_err="$LOGDIR/${backend}.stderr"
  status="$LOGDIR/${backend}.status"

  echo "RUN_START backend=$backend exe=$exe $(date -Is)"
  if [[ ! -x "$exe" ]]; then
    echo "MISSING_EXE $exe" | tee "$status"
    failed=1
    break
  fi

  start=$(date +%s.%N)
  set +e
  "$exe" "$MODE" "$BATCH" >"$raw_out" 2>"$raw_err"
  rc=$?
  set -e
  end=$(date +%s.%N)
  wall=$(python3 -c "print(f'{$end-$start:.3f}')")
  echo "RUN_END backend=$backend exit=$rc wall_s=$wall $(date -Is)"

  if [[ $rc -ne 0 ]]; then
    echo "RUN_FAIL $backend exit=$rc wall_s=$wall" | tee "$status"
    failed=1
    break
  fi
  rows=$(count_timing_rows "$raw_out")
  if [[ "$rows" -ne "$EXPECT_ROWS" ]]; then
    echo "ROWCOUNT_FAIL $backend rows=$rows expected=$EXPECT_ROWS" | tee "$status"
    failed=1
    break
  fi
  echo "OK $backend rows=$rows wall_s=$wall" | tee "$status"
done

echo "Integral,Precision,Tier,BatchSize,Time" >"$TABLE"
: >"$SUMS"
for spec in "${RUNS[@]}"; do
  IFS='|' read -r backend precision tier _ <<<"$spec"
  raw="$LOGDIR/${backend}.stdout"
  if [[ ! -f "$raw" ]]; then
    continue
  fi
  awk -F, -v p="$precision" -v t="$tier" '
    NF==3 && $1 ~ /^(BIN[0-4]|B([1-9]|1[0-6]))$/ {
      printf "%s,%s,%s,%s,%s\n", $1, p, t, $2, $3
    }
  ' "$raw" >>"$TABLE"
  sum=$(awk -F, 'NF==3 && $1 ~ /^(BIN[0-4]|B([1-9]|1[0-6]))$/ {s+=$3} END {printf "%.9f", s+0}' "$raw")
  echo "$backend kernel_time_sum_s=$sum" | tee -a "$SUMS"
done

echo "table=$TABLE"
echo "sums=$SUMS"
echo "campaign_end=$(date -Is) failed=$failed"
exit "$failed"
