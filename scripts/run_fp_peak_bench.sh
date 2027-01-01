#!/usr/bin/env bash
# Short FMA peak bench on the GPU of the current node.
# Reports achieved FP32 TFLOPS, FP64 TFLOPS, and the FP32/FP64 ratio.
# Assumes the human is already on the node. Does not ssh or qsub.
#
# Usage:
#   GPU=B300 scripts/run_fp_peak_bench.sh
#   GPU=B200 scripts/run_fp_peak_bench.sh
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
OUT="${PEAK_OUT:-$WORK/fp_peak_${GPU,,}}"
SRC="$REPO_ROOT/scripts/fp_peak_fma.cu"
BIN="$OUT/fp_peak_fma"
ITERS="${ITERS:-262144}"

source /usr/share/Modules/init/bash
module use /soft/modulefiles
if [[ "$GPU" == "B300" ]]; then
  module load gcc/11.2.0 cuda/13.3.1
  ARCH=sm_103
  EXPECT_CC=10.3
  EXPECT_UNAME=aarch64
else
  module load gcc/13.3.0 cuda/13.3.1 || module load gcc/11.2.0 cuda/13.3.1
  ARCH=sm_100
  EXPECT_CC=10.0
  EXPECT_UNAME=x86_64
fi
export PATH="/soft/compilers/cuda/cuda-13.3.1/bin:${PATH}"
export LD_LIBRARY_PATH="/soft/compilers/cuda/cuda-13.3.1/lib64:${LD_LIBRARY_PATH:-}"

if [[ "$(uname -m)" != "$EXPECT_UNAME" ]]; then
  echo "ERROR: $GPU peak bench must run on $EXPECT_UNAME, not $(uname -m) ($(hostname))" >&2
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

n="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^$/d' | wc -l)"
if [[ "$n" -ne 0 ]]; then
  echo "ERROR: GPU is not idle; refusing to overlap jobs" >&2
  nvidia-smi >&2
  exit 1
fi

mkdir -p "$OUT"
echo "hostname=$(hostname)"
echo "gpu_label=$GPU name=$GPU_NAME cc=$GPU_CC"
echo "ARCH=$ARCH"
echo "OUT=$OUT"
nvcc -O3 -std=c++17 -arch="$ARCH" "$SRC" -o "$BIN"
"$BIN" "$ITERS" | tee "$OUT/peak.stdout"
echo "peak_stdout=$OUT/peak.stdout"
