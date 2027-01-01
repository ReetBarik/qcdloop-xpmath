#!/usr/bin/env bash
# Build the vendored QCDLoop CUDA direct drivers on a B200 node
# (B200 / blackwell00 / sm_100 / x86_64).
#
# Usage (on a B200 node you already hold):
#   scripts/build_b200.sh
#
# Reuses /home/rbarik/kokkos-install-cuda-sm100 only when it is Kokkos 5.1.0,
# CUDA, BLACKWELL100, and a tiny QCDLoop GPU binary built against it runs.
# Otherwise rebuilds Kokkos 5.1.0 under $WORK. Does not submit jobs or ssh.
# Does not change the login-node CPU config.sh MACHINE=cpu setting.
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

# GPU paths. Keep these independent of the CPU KOKKOS_ROOT in config.sh.
export WORK="${WORK:-/vast/projects/pepper_hep/rbarik_qcdloop_xpmath_work}"
export QCDLOOP_SRC="${QCDLOOP_SRC:-$REPO_ROOT/qcdloop}"
export XPMATH_ROOT="${XPMATH_ROOT:-/home/rbarik/xpmath-kokkos-install-v0.4.0}"
export BUILD_JOBS="${BUILD_JOBS:-4}"
KOKKOS_ROOT_HOME="${KOKKOS_ROOT_HOME:-/home/rbarik/kokkos-install-cuda-sm100}"
KOKKOS_ROOT_WORK="${KOKKOS_ROOT_WORK:-$WORK/kokkos-install-cuda-sm100}"
BUILD_DIR="${BUILD_DIR:-$WORK/build-b200}"
LOG_DIR="${LOG_DIR:-$WORK/logs-b200}"
KOKKOS_SRC_TGZ="${KOKKOS_SRC_TGZ:-$WORK/src/kokkos-5.1.0.tar.gz}"
SMOKE_BATCH="${SMOKE_BATCH:-1024}"
CUDA_DEVICE="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$WORK" "$LOG_DIR" "$WORK/src"

echo "hostname=$(hostname)"
echo "uname_m=$(uname -m)"
if [[ "$(uname -m)" != "x86_64" ]]; then
  echo "ERROR: B200 builds require x86_64, got $(uname -m)" >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found; run this on the B200 node" >&2
  exit 1
fi
nvidia-smi --query-gpu=index,name,compute_cap --format=csv
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -d ' ')
gpu_cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
if [[ "$gpu_name" != *"B200"* || "$gpu_cc" != "10.0" ]]; then
  echo "ERROR: expected NVIDIA B200 compute capability 10.0, got name=$gpu_name cc=$gpu_cc" >&2
  exit 1
fi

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

# Prefer the Omega-xpmath B200 CUDA/CMake pins when those modules exist.
# gcc/13.3.0 matches the vendored CMakeLists libquadmath search path.
load_first gcc gcc/13.3.0 gcc/13.1.0 gcc/12.2.0 gcc/11.1.0
load_first cuda cuda/13.3.1 cuda/13.1 cuda/12.9.1
load_first cmake cmake/4.5.0 cmake/3.28.3 cmake/3.27.2

# gcc modules put an older libstdc++ on LD_LIBRARY_PATH; cmake 4.5 needs the
# system one. Same workaround as Omega-xpmath GPU builds.
cmake_cmd() {
  env -u LD_LIBRARY_PATH "$(command -v cmake)" "$@"
}

if [[ ! -f "$XPMATH_ROOT/lib64/cmake/xpmath_kokkos/xpmath_kokkosConfig.cmake" ]]; then
  echo "ERROR: xpmath_kokkos not found at $XPMATH_ROOT" >&2
  exit 1
fi

kokkos_looks_reusable() {
  local root="$1"
  local ver arch devices
  [[ -f "$root/lib64/cmake/Kokkos/KokkosConfig.cmake" ]] || return 1
  ver=$(awk -F'"' '/set\(PACKAGE_VERSION / {print $2; exit}' "$root/lib64/cmake/Kokkos/KokkosConfigVersion.cmake")
  arch=$(awk '/set\(Kokkos_ARCH / {gsub(/[()"]/, "", $2); print $2; exit}' "$root/lib64/cmake/Kokkos/KokkosConfigCommon.cmake")
  devices=$(awk '/set\(Kokkos_DEVICES / {gsub(/[()"]/, "", $2); print $2; exit}' "$root/lib64/cmake/Kokkos/KokkosConfigCommon.cmake")
  echo "kokkos_inspect root=$root version=$ver arch=$arch devices=$devices"
  [[ "$ver" == "5.1.0" ]] || return 1
  [[ "$arch" == "BLACKWELL100" ]] || return 1
  [[ "$devices" == *"CUDA"* ]] || return 1
  [[ -x "$root/bin/nvcc_wrapper" ]] || return 1
  return 0
}

rebuild_kokkos() {
  local prefix="$1"
  echo "REBUILD_KOKKOS prefix=$prefix"
  if [[ "$prefix" == /home/* ]]; then
    echo "ERROR: refusing to rebuild Kokkos into /home ($prefix)" >&2
    exit 1
  fi
  mkdir -p "$WORK/src"
  if [[ ! -f "$KOKKOS_SRC_TGZ" ]]; then
    echo "Downloading $KOKKOS_URL"
    curl -fsSL -o "$KOKKOS_SRC_TGZ" "$KOKKOS_URL"
  fi
  rm -rf "$WORK/src/kokkos-5.1.0" "$WORK/kokkos-build-cuda-sm100"
  tar -C "$WORK/src" -xzf "$KOKKOS_SRC_TGZ"
  export PATH="$WORK/src/kokkos-5.1.0/bin:$PATH"
  export NVCC_WRAPPER_DEFAULT_COMPILER
  NVCC_WRAPPER_DEFAULT_COMPILER="$(which g++)"
  cmake_cmd -S "$WORK/src/kokkos-5.1.0" -B "$WORK/kokkos-build-cuda-sm100" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=20 \
    -DCMAKE_CXX_COMPILER="$WORK/src/kokkos-5.1.0/bin/nvcc_wrapper" \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DKokkos_ENABLE_CUDA=ON \
    -DKokkos_ENABLE_CUDA_LAMBDA=ON \
    -DKokkos_ENABLE_SERIAL=ON \
    -DKokkos_ARCH_BLACKWELL100=ON \
    >"$LOG_DIR/cmake_kokkos_b200.log" 2>&1
  cmake_cmd --build "$WORK/kokkos-build-cuda-sm100" -j "$BUILD_JOBS" \
    >"$LOG_DIR/build_kokkos_b200.log" 2>&1
  cmake_cmd --install "$WORK/kokkos-build-cuda-sm100" \
    >"$LOG_DIR/install_kokkos_b200.log" 2>&1
  echo "REBUILD_KOKKOS_DONE prefix=$prefix"
}

configure_and_build_qcdloop() {
  local kokkos_root="$1"
  export KOKKOS_ROOT="$kokkos_root"
  export PATH="$KOKKOS_ROOT/bin:$PATH"
  export NVCC_WRAPPER_DEFAULT_COMPILER
  NVCC_WRAPPER_DEFAULT_COMPILER="$(which g++)"
  export DD_HOST_CXX
  DD_HOST_CXX="$(which g++)"

  echo "QCDLOOP_SHA=$QCDLOOP_SHA"
  echo "KOKKOS_ROOT=$KOKKOS_ROOT"
  echo "XPMATH_ROOT=$XPMATH_ROOT"
  echo "BUILD_DIR=$BUILD_DIR"
  echo "compiler=$(which g++)  $(g++ --version | head -1)"
  echo "nvcc=$(which nvcc)  $(nvcc --version | tail -1)"
  echo "nvcc_wrapper=$(which nvcc_wrapper)"
  echo "cmake=$(cmake_cmd --version | head -1)"
  echo "DD_HOST_CXX=$DD_HOST_CXX"
  module list 2>&1 | sed 's/^/module: /'

  rm -rf "$BUILD_DIR"
  mkdir -p "$BUILD_DIR"
  cmake_cmd -S "$QCDLOOP_SRC" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=17 \
    -DCMAKE_CXX_COMPILER="$(which nvcc_wrapper)" \
    -DCMAKE_PREFIX_PATH="$KOKKOS_ROOT;$XPMATH_ROOT" \
    -DQCDLOOP_ENABLE_XPMATH=ON \
    >"$LOG_DIR/cmake_b200.log" 2>&1

  # Direct drivers only. Strict xp backends are built if cheap, but the
  # required set is the five paper timing binaries plus the other direct
  # targets from the same CMake tree.
  cmake_cmd --build "$BUILD_DIR" -j "$BUILD_JOBS" --target \
    boxGPU_test_direct \
    boxGPU_test_direct_ff \
    boxGPU_test_direct_ff_fast \
    boxGPU_test_direct_tf \
    boxGPU_test_direct_tf_fast \
    boxGPU_test_direct_qf \
    boxGPU_test_direct_qf_fast \
    boxGPU_test_direct_dd \
    boxGPU_test_direct_dd_fast \
    >"$LOG_DIR/build_b200.log" 2>&1
}

tiny_smoke() {
  local exe="$BUILD_DIR/boxGPU_test_direct"
  local out="$LOG_DIR/kokkos_smoke_b200.stdout"
  local err="$LOG_DIR/kokkos_smoke_b200.stderr"
  echo "KOKKOS_SMOKE exe=$exe batch=$SMOKE_BATCH device=$CUDA_DEVICE"
  if [[ ! -x "$exe" ]]; then
    echo "KOKKOS_SMOKE_FAIL missing $exe"
    return 1
  fi
  set +e
  CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$exe" 0 "$SMOKE_BATCH" >"$out" 2>"$err"
  local rc=$?
  set -e
  local rows
  rows=$(awk -F, 'NF==3 && $1 ~ /^(BIN[0-4]|B([1-9]|1[0-6]))$/ {c++} END {print c+0}' "$out")
  echo "KOKKOS_SMOKE_RESULT exit=$rc rows=$rows"
  if [[ $rc -eq 0 && "$rows" -eq 21 ]]; then
    return 0
  fi
  echo "----- smoke stdout -----"
  tail -30 "$out" || true
  echo "----- smoke stderr -----"
  tail -30 "$err" || true
  return 1
}

KOKKOS_REUSED=0
if kokkos_looks_reusable "$KOKKOS_ROOT_WORK"; then
  echo "Using existing WORK Kokkos at $KOKKOS_ROOT_WORK"
  KOKKOS_ROOT="$KOKKOS_ROOT_WORK"
elif kokkos_looks_reusable "$KOKKOS_ROOT_HOME"; then
  echo "Trying existing home Kokkos at $KOKKOS_ROOT_HOME"
  KOKKOS_ROOT="$KOKKOS_ROOT_HOME"
else
  echo "No reusable Kokkos 5.1.0 CUDA BLACKWELL100 install found"
  rebuild_kokkos "$KOKKOS_ROOT_WORK"
  KOKKOS_ROOT="$KOKKOS_ROOT_WORK"
fi

configure_and_build_qcdloop "$KOKKOS_ROOT"
if tiny_smoke; then
  if [[ "$KOKKOS_ROOT" == "$KOKKOS_ROOT_HOME" ]]; then
    KOKKOS_REUSED=1
  fi
else
  if [[ "$KOKKOS_ROOT" == "$KOKKOS_ROOT_HOME" ]]; then
    echo "Home Kokkos smoke failed; rebuilding Kokkos 5.1.0 under $WORK"
    rebuild_kokkos "$KOKKOS_ROOT_WORK"
    KOKKOS_ROOT="$KOKKOS_ROOT_WORK"
    configure_and_build_qcdloop "$KOKKOS_ROOT"
    tiny_smoke
  else
    echo "ERROR: QCDLoop GPU smoke failed with Kokkos at $KOKKOS_ROOT" >&2
    exit 1
  fi
fi

echo "Built binaries in $BUILD_DIR:"
ls -1 "$BUILD_DIR"/boxGPU_test_direct*
echo "KOKKOS_ROOT=$KOKKOS_ROOT reused_home=$KOKKOS_REUSED"
echo "$KOKKOS_ROOT" >"$LOG_DIR/kokkos_root_b200.txt"
if [[ "$KOKKOS_REUSED" -eq 1 ]]; then
  echo "reused" >"$LOG_DIR/kokkos_reuse_b200.txt"
else
  echo "rebuilt_or_work" >"$LOG_DIR/kokkos_reuse_b200.txt"
fi
