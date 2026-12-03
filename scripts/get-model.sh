#!/usr/bin/env bash
# Download a small GGUF test model (Qwen3-0.6B Q8_0, ~604 MB) into ./models.
# Any GGUF works; a small model keeps benchmarks fast and comparable.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="$REPO_ROOT/models"
FILE="Qwen3-0.6B-Q8_0.gguf"
URL="https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/$FILE"

mkdir -p "$MODELS_DIR"
DEST="$MODELS_DIR/$FILE"

if [ -f "$DEST" ]; then
    echo ">> Model already present: $DEST"
else
    echo ">> Downloading $FILE"
    curl -fL --retry 3 -o "$DEST.part" "$URL"
    mv "$DEST.part" "$DEST"
fi

ls -lh "$DEST"
