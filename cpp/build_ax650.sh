#!/usr/bin/env bash
# Cross-compile the Hojo-TTS-Light-V2 AX650 C++ runtime.
#   TOOLCHAIN_ROOT=/path/to/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu \
#   BSP_MSP_DIR=/path/to/ax650n_bsp_sdk/msp/out \
#   bash cpp/build_ax650.sh
set -euo pipefail
CPP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${CPP_DIR}/.." && pwd)"
BUILD_DIR="${CPP_DIR}/build/ax650"

# Default to the shared toolchains under workspace/third_party when present.
if [[ -z "${TOOLCHAIN_ROOT:-}" ]]; then
  for cand in \
    /ai_data/AX615/hy/workspace/third_party/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu \
    "${HOME}/.cache/magnetar/bsp/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu"; do
    if [[ -x "${cand}/bin/aarch64-none-linux-gnu-g++" ]]; then TOOLCHAIN_ROOT="${cand}"; break; fi
  done
fi
if [[ -z "${BSP_MSP_DIR:-}" ]]; then
  for cand in \
    /ai_data/AX615/hy/workspace/third_party/ax650n_bsp_sdk/msp/out \
    "${HOME}/.cache/magnetar/bsp/ax650n_bsp_sdk/msp/out"; do
    if [[ -f "${cand}/include/ax_engine_api.h" ]]; then BSP_MSP_DIR="${cand}"; break; fi
  done
fi
if [[ -z "${TOOLCHAIN_ROOT:-}" || -z "${BSP_MSP_DIR:-}" ]]; then
  echo "ERROR: set TOOLCHAIN_ROOT (aarch64 gcc 9.2) and BSP_MSP_DIR (ax650n_bsp_sdk/msp/out)" >&2
  exit 2
fi
CXX="${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-g++"
CC="${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-gcc"
STRIP="${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-strip"

rm -rf "$BUILD_DIR" && mkdir -p "$BUILD_DIR"
cmake -S "$CPP_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_SYSTEM_NAME=Linux \
    -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
    -DCMAKE_C_COMPILER="${CC}" \
    -DCMAKE_CXX_COMPILER="${CXX}" \
    -DAX650=ON -DBSP_MSP_DIR="$BSP_MSP_DIR"
cmake --build "$BUILD_DIR" -j"$(nproc)"
mkdir -p "${CPP_DIR}/bin" "${ROOT}/bin"
cp "$BUILD_DIR/hojo_tts_ax650" "${CPP_DIR}/bin/hojo_tts_ax650"
"${STRIP}" --strip-unneeded "${CPP_DIR}/bin/hojo_tts_ax650" || true
cp "${CPP_DIR}/bin/hojo_tts_ax650" "${ROOT}/bin/hojo_tts_ax650"
echo "Built: ${ROOT}/bin/hojo_tts_ax650"
