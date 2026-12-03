#!/usr/bin/env bash
# Build llama.cpp with the Vulkan backend (Intel iGPU via Mesa ANV).
#
# Prerequisites:
#   sudo ./scripts/install-deps-vulkan.sh
#
# Notes:
#   - Debian ships the SPIR-V headers but NOT the SPIRV-HeadersConfig.cmake file
#     that llama.cpp's Vulkan CMake requires. This script writes a minimal config
#     to /usr/local/lib/cmake/SPIRV-Headers/ so find_package() succeeds without
#     patching llama.cpp.
#   - The build generates ~790 shader variants with glslc; expect a long compile
#     on few cores.
#
# Result: ./llama.cpp/build-vulkan/bin/{llama-cli,llama-bench,llama-server}
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$REPO_ROOT/llama.cpp}"
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp}"
BUILD_DIR="$LLAMA_DIR/build-vulkan"
JOBS="${JOBS:-$(nproc)}"

# --- SPIRV-Headers CMake config workaround (Debian gap) ---------------------
SPIRV_CFG_DIR="/usr/local/lib/cmake/SPIRV-Headers"
if [ ! -f "$SPIRV_CFG_DIR/SPIRV-HeadersConfig.cmake" ]; then
    echo ">> Writing minimal SPIRV-HeadersConfig.cmake (Debian does not ship it)"
    sudo mkdir -p "$SPIRV_CFG_DIR"
    sudo tee "$SPIRV_CFG_DIR/SPIRV-HeadersConfig.cmake" >/dev/null <<'CFG'
# Minimal config so llama.cpp's find_package(SPIRV-Headers) succeeds on Debian,
# which installs headers under /usr/include/spirv but provides no CMake config.
if(NOT TARGET SPIRV-Headers::SPIRV-Headers)
  add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)
  set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "/usr/include")
endif()
CFG
fi

if [ ! -d "$LLAMA_DIR/.git" ]; then
    echo ">> Cloning llama.cpp into $LLAMA_DIR"
    git clone --depth 1 "$LLAMA_REPO" "$LLAMA_DIR"
else
    echo ">> Using existing clone at $LLAMA_DIR"
fi

echo ">> Configuring $BUILD_DIR"
cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=ON \
    -DLLAMA_CURL=OFF \
    -DSPIRV-Headers_DIR="$SPIRV_CFG_DIR"

echo ">> Building with $JOBS jobs (shader generation is slow)"
cmake --build "$BUILD_DIR" -j "$JOBS"

echo ">> Done. Binaries in $BUILD_DIR/bin"
ls -1 "$BUILD_DIR/bin" | grep -E 'llama-(cli|bench|server)'
echo ">> Vulkan devices:"
"$BUILD_DIR/bin/llama-cli" --list-devices 2>/dev/null | grep -i 'vulkan\|GPU' || true
