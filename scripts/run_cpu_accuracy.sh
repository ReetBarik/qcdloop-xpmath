#!/usr/bin/env bash
# Run the CPU Serial 100k box accuracy campaign with the direct drivers.
# Writes raw CSVs under $WORK. Does not submit jobs or ssh.
#
# Usage (after scripts/build_cpu.sh):
#   scripts/run_cpu_accuracy.sh
#
# Defaults: mode 1, batch 100000, at most 4 concurrent Serial jobs.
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

source /usr/share/Modules/init/bash
module use /soft/modulefiles
module load gcc/13.3.0

BUILD_DIR="${BUILD_DIR:-$WORK/build-cpu}"
OUT="${ACCURACY_OUT:-$WORK/cpu_accuracy_100k}"
LOGDIR="$OUT/logs"
BATCH="${BATCH:-100000}"
EXPECT_ROWS=$((BATCH * 21))
EXPECT_PER_TAG="$BATCH"
MAX_JOBS="${MAX_JOBS:-4}"

mkdir -p "$OUT" "$LOGDIR"

TAGS=(BIN0 BIN1 BIN2 BIN3 BIN4 B1 B2 B3 B4 B5 B6 B7 B8 B9 B10 B11 B12 B13 B14 B15 B16)

RUNS=(
  "box_dp.csv|$BUILD_DIR/boxGPU_test_direct"
  "box_ff.csv|$BUILD_DIR/boxGPU_test_direct_ff"
  "box_ff_fast.csv|$BUILD_DIR/boxGPU_test_direct_ff_fast"
  "box_tf.csv|$BUILD_DIR/boxGPU_test_direct_tf"
  "box_tf_fast.csv|$BUILD_DIR/boxGPU_test_direct_tf_fast"
  "box_qf.csv|$BUILD_DIR/boxGPU_test_direct_qf"
  "box_qf_fast.csv|$BUILD_DIR/boxGPU_test_direct_qf_fast"
  "box_dd.csv|$BUILD_DIR/boxGPU_test_direct_dd"
  "box_dd_fast.csv|$BUILD_DIR/boxGPU_test_direct_dd_fast"
)

validate_csv() {
  local csv="$1"
  local rows
  rows=$(wc -l < "$csv")
  if [[ "$rows" -ne "$EXPECT_ROWS" ]]; then
    echo "ROWCOUNT_FAIL $csv rows=$rows expected=$EXPECT_ROWS"
    return 1
  fi
  local counts
  counts=$(awk -F, '{c[$1]++} END {for (t in c) printf "%s %d\n", t, c[t]}' "$csv")
  local tag n
  for tag in "${TAGS[@]}"; do
    n=$(awk -v t="$tag" '$1==t {print $2}' <<<"$counts")
    n=${n:-0}
    if [[ "$n" -ne "$EXPECT_PER_TAG" ]]; then
      echo "TAGCOUNT_FAIL $csv tag=$tag count=$n expected=$EXPECT_PER_TAG"
      return 1
    fi
  done
  local ntags
  ntags=$(wc -l <<<"$counts")
  if [[ "$ntags" -ne 21 ]]; then
    echo "TAGSET_FAIL $csv ntags=$ntags"
    echo "$counts"
    return 1
  fi
  local first
  first=$(head -1 "$csv")
  case "$first" in
    BIN0,1,*) ;;
    *)
      echo "FIRSTLINE_FAIL $csv first=$first"
      return 1
      ;;
  esac
  echo "VALIDATE_OK $csv rows=$rows tags=21x${EXPECT_PER_TAG}"
  return 0
}

run_one() {
  local csv_name="$1"
  local exe="$2"
  local stem=${csv_name%.csv}
  local raw_out=$LOGDIR/${stem}.stdout
  local raw_err=$LOGDIR/${stem}.stderr
  local csv=$OUT/$csv_name
  local status=$LOGDIR/${stem}.status

  echo "RUN_START $stem exe=$exe $(date -Is)"
  if [[ ! -x "$exe" ]]; then
    echo "MISSING_EXE $exe" >"$status"
    echo "MISSING_EXE $exe"
    return 1
  fi

  local start end wall rc
  start=$(date +%s.%N)
  "$exe" 1 "$BATCH" >"$raw_out" 2>"$raw_err"
  rc=$?
  end=$(date +%s.%N)
  wall=$(python3 -c "print(f'{$end-$start:.3f}')")
  echo "RUN_END $stem exit=$rc wall_s=$wall $(date -Is)"

  if [[ $rc -ne 0 ]]; then
    echo "RUN_FAIL $stem exit=$rc wall_s=$wall" >"$status"
    echo "RUN_FAIL $stem exit=$rc; leaving logs, not writing CSV"
    return 1
  fi

  tail -n +4 "$raw_out" >"$csv"
  if validate_csv "$csv"; then
    echo "OK $stem wall_s=$wall" >"$status"
    return 0
  else
    echo "VALIDATE_FAIL $stem wall_s=$wall" >"$status"
    echo "VALIDATE_FAIL $stem"
    return 1
  fi
}

echo "QCDLOOP_SHA=$QCDLOOP_SHA"
echo "BUILD_DIR=$BUILD_DIR"
echo "OUT=$OUT"
echo "BATCH=$BATCH"
echo "MAX_JOBS=$MAX_JOBS"
echo "compiler=$(which g++)  $(g++ --version | head -1)"

pids=()
failed=0
for spec in "${RUNS[@]}"; do
  csv_name=${spec%%|*}
  exe=${spec##*|}
  while (( ${#pids[@]} >= MAX_JOBS )); do
    if ! wait -n; then
      failed=1
    fi
    alive=()
    for p in "${pids[@]}"; do
      if kill -0 "$p" 2>/dev/null; then
        alive+=("$p")
      fi
    done
    pids=("${alive[@]}")
  done
  run_one "$csv_name" "$exe" &
  pids+=("$!")
  echo "LAUNCHED $csv_name pid=$! concurrent=${#pids[@]} $(date -Is)"
done

for p in "${pids[@]}"; do
  if ! wait "$p"; then
    failed=1
  fi
done

echo "=== per-backend status ==="
for spec in "${RUNS[@]}"; do
  csv_name=${spec%%|*}
  stem=${csv_name%.csv}
  if [[ -f $LOGDIR/${stem}.status ]]; then
    cat "$LOGDIR/${stem}.status"
  else
    echo "MISSING_STATUS $stem"
    failed=1
  fi
done

echo "campaign_end=$(date -Is) failed=$failed"
exit "$failed"
