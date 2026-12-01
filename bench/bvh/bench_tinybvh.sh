#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
CXX="${CXX:-clang++}"
TINYBVH_DIR="${TINYBVH_DIR:-external/tinybvh}"
SOURCE="${SOURCE:-${SCRIPT_DIR}/bench_tinybvh.cpp}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/__mojocache__/bench/bench_tinybvh}"
OBJ_PATH="${1:-./assets/dragon/dragon.obj}"
CPU_LIST="$(taskset -pc $$ | sed 's/.*: //')"
SINGLE_CPU="${BVH_BENCH_SINGLE_CPU:-${CPU_LIST%%[-,]*}}"

cd "${ROOT_DIR}"
mkdir -p "$(dirname -- "${OUTPUT}")"

if [[ ! -f "${TINYBVH_DIR}/tiny_bvh.h" ]]; then
    echo "error: ${TINYBVH_DIR}/tiny_bvh.h not found" >&2
    echo "Clone TinyBVH there, or set TINYBVH_DIR." >&2
    exit 1
fi

# clang++: warning: argument '-Ofast' is deprecated; use '-O3 -ffast-math'
"${CXX}" \
    -std=c++20 \
    -O3 \
    -ffast-math \
    -DNDEBUG \
    -march=native \
    -mavx2 \
    -mfma \
    -I"${TINYBVH_DIR}" \
    "${SOURCE}" \
    -o "${OUTPUT}"

taskset -c "${SINGLE_CPU}" "${OUTPUT}" "${OBJ_PATH}"
