#!/usr/bin/env bash
# Build the standalone targets, validate each compiler's output and compare it.
set -eo pipefail
cd "$(dirname "$0")/../.."
cache="${EM_CACHE:-$PWD/build-shader-wasm64/em-cache}"
if [[ -f "${EMSDK:-/opt/emsdk}/emsdk_env.sh" ]]; then
    EMSDK_QUIET=1 source "${EMSDK:-/opt/emsdk}/emsdk_env.sh"
fi
export EM_CACHE="$cache"
set -u

# Prefer the user's rootless socket if the configured local socket is missing.
socket="/run/user/$(id -u)/docker.sock"
host="${DOCKER_HOST:-unix://}"
if [[ -S "$socket" && $host == unix://* && ! -S ${host#unix://} ]]; then
    export DOCKER_HOST="unix://$socket"
fi
image="${WASMNX_NAGA_IMAGE:-wasmnx-naga}"
docker image inspect "$image" >/dev/null 2>&1 || docker build -t "$image" tests/shader_wgsl/validator
chrome="${WASMNX_WEBGPU_CHROME:-$(command -v google-chrome || command -v chromium || true)}"
if [[ -z "$chrome" ]]; then
    echo "Chrome unavailable. Skipping WebGPU readback tests."
fi

for target in native wasm64; do
    dir="build-shader-$target"
    configure=(cmake -DCMAKE_CXX_COMPILER=clang++)
    if [[ $target == wasm64 ]]; then
        configure=(emcmake cmake)
    fi
    "${configure[@]}" -S src/shader_wgsl -B "$dir" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
        -DWASMNX_NAGA_IMAGE="$image" -DWASMNX_WEBGPU_CHROME="$chrome"
    cmake --build "$dir" --parallel "${JOBS:-6}"
    (cd "$dir" && ctest --output-on-failure)
done
diff -qr build-shader-{native,wasm64}/tests/wgsl
echo "Native and WASM64 WGSL outputs match."
