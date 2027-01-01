#!/usr/bin/env bash
# Build the vendored QCDLoop B300 CUDA direct drivers, including the
# xpmath box backends. Run this on a B300 node you already hold.
#
# Usage (B300 node):
#   scripts/build_b300.sh
#
# Requires: gcc/11.2.0, cmake/3.22.1, cuda/13.3.1, Kokkos 5.1 CUDA
# BLACKWELL103, xpmath-kokkos v0.4.0.
# Does not submit jobs or ssh.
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

# GPU paths are independent of the login-node MACHINE=cpu config.
export MACHINE=b300
export WORK="${WORK:-/vast/projects/pepper_hep/rbarik_qcdloop_xpmath_work}"
export QCDLOOP_SRC="${QCDLOOP_SRC:-$REPO_ROOT/qcdloop}"
export XPMATH_ROOT="${XPMATH_ROOT_B300:-/home/rbarik/xpmath-kokkos-install-v0.4.0}"
KOKKOS_REUSE_ROOT="${KOKKOS_REUSE_ROOT:-/home/rbarik/qcdl_gb300/kokkos/install/kokkos-5.1.0-gb300/Release}"
KOKKOS_ROOT_B300="${KOKKOS_ROOT_B300:-}"
BUILD_DIR="${BUILD_DIR:-$WORK/build-b300}"
LOG_DIR="${LOG_DIR:-$WORK/logs-b300}"
# Login-node config.sh sets BUILD_JOBS for the CPU Serial build. B300
# compiles use their own modest default unless BUILD_JOBS_B300 is set.
BUILD_JOBS="${BUILD_JOBS_B300:-8}"

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "ERROR: B300 builds must run on aarch64, not $(uname -m) ($(hostname))" >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found on $(hostname)" >&2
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
module load gcc/11.2.0 cmake/3.22.1 cuda/13.3.1

export PATH="/soft/compilers/cuda/cuda-13.3.1/bin:${PATH}"
export LD_LIBRARY_PATH="/soft/compilers/cuda/cuda-13.3.1/lib64:${LD_LIBRARY_PATH:-}"
export DD_HOST_CXX
DD_HOST_CXX="$(which g++)"

mkdir -p "$BUILD_DIR" "$LOG_DIR" "$WORK"

kokkos_metadata_ok() {
  local root="$1"
  local cfg="$root/lib64/cmake/Kokkos/KokkosConfig.cmake"
  local ver="$root/lib64/cmake/Kokkos/KokkosConfigVersion.cmake"
  local common="$root/lib64/cmake/Kokkos/KokkosConfigCommon.cmake"
  [[ -f "$cfg" && -f "$ver" && -f "$common" ]] || return 1
  grep -q 'PACKAGE_VERSION "5.1.0"' "$ver" || return 1
  grep -q 'Kokkos_ENABLE_CUDA ON\|Kokkos_DEVICES.*CUDA' "$common" || return 1
  grep -q 'Kokkos_ARCH BLACKWELL103' "$common" || return 1
  [[ -x "$root/bin/nvcc_wrapper" ]] || return 1
  return 0
}

rebuild_kokkos() {
  local src_dir="$WORK/src/kokkos-5.1.0"
  local tar="$WORK/src/kokkos-5.1.0.tar.gz"
  local build_dir="$WORK/kokkos-b300-build"
  local install_dir="$WORK/kokkos-install-b300"
  mkdir -p "$WORK/src"
  if [[ ! -f "$src_dir/CMakeLists.txt" ]]; then
    if [[ ! -f "$tar" ]]; then
      echo "Downloading Kokkos $KOKKOS_VERSION to $tar"
      curl -L "$KOKKOS_URL" -o "$tar"
    fi
    tar -C "$WORK/src" -xzf "$tar"
  fi
  echo "Rebuilding Kokkos $KOKKOS_VERSION under $install_dir"
  rm -rf "$build_dir"
  cmake -S "$src_dir" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=20 \
    -DCMAKE_CXX_COMPILER="$(which g++)" \
    -DCMAKE_INSTALL_PREFIX="$install_dir" \
    -DKokkos_ENABLE_SERIAL=ON \
    -DKokkos_ENABLE_CUDA=ON \
    -DKokkos_ARCH_BLACKWELL103=ON \
    -DKokkos_ENABLE_CUDA_LAMBDA=ON \
    -DKokkos_ENABLE_CUDA_CONSTEXPR=ON \
    >"$LOG_DIR/cmake_kokkos_b300.log" 2>&1
  cmake --build "$build_dir" -j "$BUILD_JOBS" --target install \
    >"$LOG_DIR/build_kokkos_b300.log" 2>&1
  KOKKOS_ROOT_B300="$install_dir"
}

tiny_gpu_run() {
  local exe="$1"
  local out="$LOG_DIR/kokkos_tiny_run.stdout"
  local err="$LOG_DIR/kokkos_tiny_run.stderr"
  if [[ ! -x "$exe" ]]; then
    echo "ERROR: tiny GPU binary missing: $exe" >&2
    return 1
  fi
  if ! "$exe" 0 1000 BIN0 >"$out" 2>"$err"; then
    echo "ERROR: tiny QCDLoop GPU binary failed" >&2
    cat "$err" >&2 || true
    return 1
  fi
  if ! grep -q '^BIN0,1000,' "$out"; then
    echo "ERROR: tiny QCDLoop GPU binary did not print a BIN0 timing row" >&2
    cat "$out" >&2 || true
    return 1
  fi
  echo "KOKKOS_TINY_RUN_OK $exe"
}

configure_qcdloop() {
  export PATH="$KOKKOS_ROOT_B300/bin:$PATH"
  cmake -S "$QCDLOOP_SRC" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=17 \
    -DCMAKE_CXX_COMPILER="$KOKKOS_ROOT_B300/bin/nvcc_wrapper" \
    -DCMAKE_PREFIX_PATH="$KOKKOS_ROOT_B300;$XPMATH_ROOT" \
    -DQCDLOOP_ENABLE_XPMATH=ON \
    >"$LOG_DIR/cmake_b300.log" 2>&1
}

# CMake's top-level Unix Makefile sets .NOTPARALLEL, so naming several
# targets on `cmake --build --target A B C` compiles them one at a time.
# Drive Makefile2 directly so -j applies across the direct binaries.
build_direct_targets() {
  local log="$1"
  shift
  local make_targets=()
  local t
  for t in "$@"; do
    make_targets+=("CMakeFiles/${t}.dir/all")
  done
  cmake -E chdir "$BUILD_DIR" make -f CMakeFiles/Makefile2 -j "$BUILD_JOBS" \
    "${make_targets[@]}" >"$log" 2>&1
}

echo "hostname=$(hostname)"
echo "uname=$(uname -m)"
echo "gpu=$GPU_NAME compute_cap=$GPU_CC"
echo "QCDLOOP_SHA=$QCDLOOP_SHA"
echo "XPMATH_ROOT=$XPMATH_ROOT"
echo "BUILD_DIR=$BUILD_DIR"
echo "compiler=$(which g++)  $(g++ --version | head -1)"
echo "cmake=$(cmake --version | head -1)"
echo "nvcc=$(nvcc --version | tail -1)"
echo "BUILD_JOBS=$BUILD_JOBS"

KOKKOS_REUSED=0
if [[ -n "$KOKKOS_ROOT_B300" ]]; then
  echo "Using caller-supplied KOKKOS_ROOT_B300=$KOKKOS_ROOT_B300"
elif kokkos_metadata_ok "$KOKKOS_REUSE_ROOT"; then
  KOKKOS_ROOT_B300="$KOKKOS_REUSE_ROOT"
  KOKKOS_REUSED=1
  echo "Kokkos metadata OK at reuse path $KOKKOS_REUSE_ROOT"
else
  echo "Existing Kokkos reuse path failed metadata check; rebuilding under $WORK"
  rebuild_kokkos
fi

if [[ ! -f "$XPMATH_ROOT/lib64/cmake/xpmath_kokkos/xpmath_kokkosConfig.cmake" ]]; then
  echo "ERROR: xpmath_kokkos not found at $XPMATH_ROOT" >&2
  exit 1
fi
if ! kokkos_metadata_ok "$KOKKOS_ROOT_B300"; then
  echo "ERROR: Kokkos at $KOKKOS_ROOT_B300 is not 5.1.0 CUDA BLACKWELL103" >&2
  exit 1
fi

echo "KOKKOS_ROOT=$KOKKOS_ROOT_B300"
configure_qcdloop

# Build the double direct driver first and require that it actually runs.
build_direct_targets "$LOG_DIR/build_b300_double.log" boxGPU_test_direct

if ! tiny_gpu_run "$BUILD_DIR/boxGPU_test_direct"; then
  if [[ "$KOKKOS_REUSED" -eq 1 ]]; then
    echo "Reused Kokkos failed the tiny GPU run; rebuilding under $WORK"
    rebuild_kokkos
    rm -rf "$BUILD_DIR"
    mkdir -p "$BUILD_DIR"
    configure_qcdloop
    build_direct_targets "$LOG_DIR/build_b300_double.log" boxGPU_test_direct
    tiny_gpu_run "$BUILD_DIR/boxGPU_test_direct"
    KOKKOS_REUSED=0
  else
    exit 1
  fi
fi

DIRECT_TARGETS=(
  boxGPU_test_direct
  boxGPU_test_direct_ff
  boxGPU_test_direct_ff_fast
  boxGPU_test_direct_tf
  boxGPU_test_direct_tf_fast
  boxGPU_test_direct_qf
  boxGPU_test_direct_qf_fast
  boxGPU_test_direct_dd
  boxGPU_test_direct_dd_fast
)

build_direct_targets "$LOG_DIR/build_b300.log" "${DIRECT_TARGETS[@]}"

echo "KOKKOS_REUSED=$KOKKOS_REUSED"
echo "KOKKOS_ROOT=$KOKKOS_ROOT_B300"
echo "Built binaries in $BUILD_DIR:"
ls -1 "$BUILD_DIR"/boxGPU_test_direct*
