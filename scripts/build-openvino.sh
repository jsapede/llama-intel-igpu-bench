#!/usr/bin/env bash
# Build llama.cpp with the OpenVINO backend (CPU or Intel iGPU).
#
# Prerequisites:
#   1. Intel OpenVINO runtime installed (archive from Intel, or distro package).
#      Set OpenVINO_DIR to the CMake config dir, e.g.:
#        export OpenVINO_DIR=/opt/intel/openvino/runtime/cmake
#        source /opt/intel/openvino/setupvars.sh
#   2. For Gen9/9.5 iGPUs (UHD 630 class) you need the "legacy1" driver stack
#      (OpenCL libigdrcl_legacy1 + Level Zero libze_intel_gpu_legacy1) so that
#      clinfo shows the device and OpenVINO lists GPU. See COOKBOOK.md §4.1.
#
# Result: ./llama.cpp/build-openvino/bin/{llama-cli,llama-bench,llama-server}
# Device selection at runtime: GGML_OPENVINO_DEVICE=CPU|GPU
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$REPO_ROOT/llama.cpp}"
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp}"
BUILD_DIR="$LLAMA_DIR/build-openvino"
JOBS="${JOBS:-$(nproc)}"

if [ -z "${OpenVINO_DIR:-}" ]; then
    echo "ERROR: OpenVINO_DIR is not set." >&2
    echo "  export OpenVINO_DIR=/path/to/openvino/runtime/cmake" >&2
    echo "  (then: source /path/to/openvino/setupvars.sh)" >&2
    exit 1
fi
if [ ! -f "$OpenVINO_DIR/OpenVINOConfig.cmake" ]; then
    echo "ERROR: no OpenVINOConfig.cmake in OpenVINO_DIR=$OpenVINO_DIR" >&2
    exit 1
fi

# ggml-openvino compiles against the OpenCL headers. Debian ships them only with
# the -dev packages; without them cmake fails with:
#   Could NOT find OpenCL (missing: OpenCL_LIBRARY OpenCL_INCLUDE_DIR)
if [ ! -f /usr/include/CL/cl.h ]; then
    echo "ERROR: OpenCL headers missing (required by GGML_OPENVINO)." >&2
    echo "  Run: sudo ./scripts/install-deps-openvino.sh" >&2
    exit 1
fi

if [ ! -d "$LLAMA_DIR/.git" ]; then
    echo ">> Cloning llama.cpp into $LLAMA_DIR"
    git clone --depth 1 "$LLAMA_REPO" "$LLAMA_DIR"
else
    echo ">> Using existing clone at $LLAMA_DIR"
fi

echo ">> Configuring $BUILD_DIR (OpenVINO_DIR=$OpenVINO_DIR)"
cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_OPENVINO=ON \
    -DLLAMA_CURL=OFF \
    -DOpenVINO_DIR="$OpenVINO_DIR"

echo ">> Building with $JOBS jobs"
cmake --build "$BUILD_DIR" -j "$JOBS"

echo ">> Done. Binaries in $BUILD_DIR/bin"
echo ">> Devices visible to OpenVINO:"
"$BUILD_DIR/bin/llama-cli" --list-devices 2>/dev/null || true
