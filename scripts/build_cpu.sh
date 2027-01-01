#!/usr/bin/env bash
# Build the vendored QCDLoop CPU Serial drivers, including every xpmath
# box backend (dd/ff/tf/qf, strict and fast) and the direct drivers.
#
# Usage (login node):
#   scripts/build_cpu.sh
#
# Requires: gcc/13.3.0, cmake/3.28.3, Kokkos 5.1 Serial, xpmath-kokkos v0.4.0.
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

source /usr/share/Modules/init/bash
module use /soft/modulefiles
module load gcc/13.3.0 cmake/3.28.3

if [[ ! -f "$KOKKOS_ROOT/lib64/cmake/Kokkos/KokkosConfig.cmake" ]]; then
  echo "ERROR: Kokkos not found at $KOKKOS_ROOT" >&2
  exit 1
fi
if [[ ! -f "$XPMATH_ROOT/lib64/cmake/xpmath_kokkos/xpmath_kokkosConfig.cmake" ]]; then
  echo "ERROR: xpmath_kokkos not found at $XPMATH_ROOT" >&2
  exit 1
fi

BUILD_DIR="${BUILD_DIR:-$WORK/build-cpu}"
LOG_DIR="${LOG_DIR:-$WORK/logs}"
mkdir -p "$BUILD_DIR" "$LOG_DIR"

echo "QCDLOOP_SHA=$QCDLOOP_SHA"
echo "KOKKOS_ROOT=$KOKKOS_ROOT"
echo "XPMATH_ROOT=$XPMATH_ROOT"
echo "BUILD_DIR=$BUILD_DIR"
echo "compiler=$(which g++)  $(g++ --version | head -1)"
echo "cmake=$(cmake --version | head -1)"

# Quad inputs are compiled with host g++ (quadmath.h). On x86_64 that is the
# same compiler CMake uses for the rest of the Serial build.
export DD_HOST_CXX
DD_HOST_CXX="$(which g++)"

cmake -S "$QCDLOOP_SRC" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_STANDARD=17 \
  -DCMAKE_CXX_COMPILER="$(which g++)" \
  -DCMAKE_PREFIX_PATH="$KOKKOS_ROOT;$XPMATH_ROOT" \
  -DQCDLOOP_ENABLE_XPMATH=ON \
  >"$LOG_DIR/cmake_cpu.log" 2>&1

# Login nodes can refuse extra compiler processes under high -j; keep this modest.
cmake --build "$BUILD_DIR" -j "$BUILD_JOBS" \
  >"$LOG_DIR/build_cpu.log" 2>&1

echo "Built binaries in $BUILD_DIR:"
ls -1 "$BUILD_DIR"/boxGPU_test_direct* "$BUILD_DIR"/boxGPU_test "$BUILD_DIR"/tadpoleGPU_test \
      "$BUILD_DIR"/bubbleGPU_test "$BUILD_DIR"/triangleGPU_test
