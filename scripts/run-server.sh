#!/usr/bin/env bash
# Launch llama-server for interactive use.
#
# Usage:
#   ./scripts/run-server.sh avx2 [extra llama-server args]
#   ./scripts/run-server.sh openvino-gpu [extra args]
#   ./scripts/run-server.sh openvino-cpu [extra args]
#   ./scripts/run-server.sh vulkan [extra args]
#
# Environment:
#   MODEL     path to GGUF (default: ./models/Qwen3-0.6B-Q8_0.gguf)
#   HOST      bind address (default: 127.0.0.1)
#   PORT      port (default: 8080)
#   CTX       context size (default: 8192)
#
# The two-server "hybrid": run openvino-gpu on one port for batch/RAG workloads
# and avx2 on another for interactive chat, then route requests by need.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-$REPO_ROOT/models/Qwen3-0.6B-Q8_0.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-8192}"

backend="${1:-avx2}"; shift || true
args=("$@")

# OpenVINO runtime libs/plugins are located through setupvars.sh. It must be
# sourced inside a function: the script runs `shift` on the caller's positional
# parameters, which would silently eat this script's arguments if sourced at the
# top level (the "-p/-n" disappearing bug seen in practice).
load_openvino_env() {
    local setup="${OpenVINO_SETUP:-/opt/intel/openvino/setupvars.sh}"
    if [ -f "$setup" ]; then
        . "$setup" >/dev/null 2>&1 || true
    fi
}

case "$backend" in
    avx2)
        BIN="$REPO_ROOT/llama.cpp/build-avx2/bin/llama-server"
        ;;
    openvino-gpu)
        BIN="$REPO_ROOT/llama.cpp/build-openvino/bin/llama-server"
        export GGML_OPENVINO_DEVICE=GPU
        load_openvino_env
        ;;
    openvino-cpu)
        BIN="$REPO_ROOT/llama.cpp/build-openvino/bin/llama-server"
        export GGML_OPENVINO_DEVICE=CPU
        load_openvino_env
        ;;
    vulkan)
        BIN="$REPO_ROOT/llama.cpp/build-vulkan/bin/llama-server"
        ;;
    *)
        echo "Unknown backend: $backend (use avx2|openvino-gpu|openvino-cpu|vulkan)" >&2
        exit 1
        ;;
esac

if [ ! -x "$BIN" ]; then
    echo "ERROR: server binary not built: $BIN" >&2
    exit 1
fi

echo ">> Starting $backend on http://$HOST:$PORT (ctx=$CTX)"
exec "$BIN" -m "$MODEL" --jinja -c "$CTX" --host "$HOST" --port "$PORT" "${args[@]}"
