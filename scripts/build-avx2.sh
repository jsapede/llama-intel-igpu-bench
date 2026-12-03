#!/usr/bin/env bash
# Clone (if needed) and build llama.cpp with the native AVX2 CPU backend.
# Result: ./llama.cpp/build-avx2/bin/{llama-cli,llama-bench,llama-server}
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$REPO_ROOT/llama.cpp}"
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp}"
BUILD_DIR="$LLAMA_DIR/build-avx2"
JOBS="${JOBS:-$(nproc)}"

if [ ! -d "$LLAMA_DIR/.git" ]; then
    echo ">> Cloning llama.cpp into $LLAMA_DIR"
    git clone --depth 1 "$LLAMA_REPO" "$LLAMA_DIR"
else
    echo ">> Using existing clone at $LLAMA_DIR"
fi

echo ">> Configuring $BUILD_DIR"
cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF

echo ">> Building with $JOBS jobs"
cmake --build "$BUILD_DIR" -j "$JOBS"

echo ">> Done. Binaries in $BUILD_DIR/bin"
ls -1 "$BUILD_DIR/bin" | grep -E 'llama-(cli|bench|server)'
