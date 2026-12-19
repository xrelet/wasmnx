#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ELF2NSO="${REPO_ROOT}/tools/nso_pack/elf2nso.py"
INC_DIR="${SCRIPT_DIR}/include"
CRT0="${INC_DIR}/crt0.S"

KEEP_OUT=0
if [[ $# -ge 1 ]]; then
    OUT_DIR="$1"
    mkdir -p "${OUT_DIR}"
    KEEP_OUT=1
else
    OUT_DIR="$(mktemp -d -t wasmnx_guest_nso.XXXXXX)"
    trap 'rm -rf "${OUT_DIR}"' EXIT
fi

NSO_DIR="${OUT_DIR}/nsos"
mkdir -p "${NSO_DIR}"

TESTS=(
    "01_alu_neon"
    "02_memory_alias"
    "03_ipc_services"
    "04_threads_mutex"
    "05_nvn_triangle"
)

echo "=== [1/3] Compiling & Packing 5 AArch64 Switch Guest NSOs into ${NSO_DIR} ==="
for name in "${TESTS[@]}"; do
    src="${SCRIPT_DIR}/${name}.c"
    out_nso="${NSO_DIR}/${name}.nso"
    python3 "${ELF2NSO}" build \
        "${CRT0}" "${src}" \
        -I "${INC_DIR}" \
        -O 2 \
        --compress \
        --module-name "${name}" \
        -o "${out_nso}"
done

# Also build an uncompressed variant of 05_nvn_triangle to exercise both LZ4 and raw paths
python3 "${ELF2NSO}" build \
    "${CRT0}" "${SCRIPT_DIR}/05_nvn_triangle.c" \
    -I "${INC_DIR}" \
    -O 2 \
    --no-compress \
    --module-name "05_nvn_triangle" \
    -o "${NSO_DIR}/05_nvn_triangle_uncompressed.nso"

echo ""
echo "=== [2/3] Running elf2nso.py --verify on all generated NSOs ==="
for name in "${TESTS[@]}"; do
    extra_args=(--expect-symbol _start --expect-symbol main)
    if [[ "${name}" == "05_nvn_triangle" ]]; then
        extra_args+=(--expect-symbol nvnBootstrapLoader)
    fi
    python3 "${ELF2NSO}" --verify \
        "${NSO_DIR}/${name}.nso" \
        --repo-root "${REPO_ROOT}" \
        "${extra_args[@]}"
done
python3 "${ELF2NSO}" --verify \
    "${NSO_DIR}/05_nvn_triangle_uncompressed.nso" \
    --repo-root "${REPO_ROOT}" \
    --expect-symbol _start --expect-symbol main --expect-symbol nvnBootstrapLoader

echo ""
echo "=== [3/3] Building & Running C++ ProcessLoader Verification Test ==="
RUNTIME_BUILD="${OUT_DIR}/runtime_build"
cmake -S "${REPO_ROOT}" -B "${RUNTIME_BUILD}" \
    -DCMAKE_C_COMPILER=clang \
    -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "${RUNTIME_BUILD}" --target wasmnx_runtime -j"$(nproc)" >/dev/null

VERIFY_BIN="${OUT_DIR}/verify_process_loader"
MCL_LIB="$(find "${RUNTIME_BUILD}/third_party/dynarmic" -name 'libmcl.a' | head -n 1)"
FMT_LIB="$(find "${RUNTIME_BUILD}/third_party/dynarmic" -name 'libfmt.a' | head -n 1)"
clang++ -std=c++20 -O2 -Wall -Wextra \
    -I "${REPO_ROOT}/src" \
    "${SCRIPT_DIR}/verify_process_loader.cpp" \
    "${RUNTIME_BUILD}/src/runtime/libwasmnx_runtime.a" \
    "${RUNTIME_BUILD}/third_party/dynarmic/libdynarmic_a64_ir.a" \
    "${MCL_LIB}" \
    "${FMT_LIB}" \
    -lpthread \
    -o "${VERIFY_BIN}"

"${VERIFY_BIN}" "${NSO_DIR}"

if [[ "${KEEP_OUT}" -eq 1 ]]; then
    echo ""
    echo "Generated NSOs kept in: ${NSO_DIR}"
fi
