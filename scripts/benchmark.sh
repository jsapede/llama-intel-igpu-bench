#!/usr/bin/env bash
# Benchmark every built backend on the same model and print a combined table.
#
# Runs one backend at a time on purpose: concurrent llama-bench runs saturate
# RAM and swap, producing garbage and possibly a process stuck in D state.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-$REPO_ROOT/models/Qwen3-0.6B-Q8_0.gguf}"
THREADS="${THREADS:-2}"
PP="${PP:-64}"
TG="${TG:-32}"
REPS="${REPS:-1}"

if [ ! -f "$MODEL" ]; then
    echo "ERROR: model not found: $MODEL" >&2
    echo "Run ./scripts/get-model.sh first, or set MODEL=/path/to/model.gguf" >&2
    exit 1
fi

# Locate OpenVINO runtime libs/plugins. Sourcing setupvars.sh inside a function
# keeps it from running `shift` on this script's positional parameters.
load_openvino_env() {
    local setup="${OpenVINO_SETUP:-/opt/intel/openvino/setupvars.sh}"
    if [ -f "$setup" ]; then
        . "$setup" >/dev/null 2>&1 || true
    fi
}
load_openvino_env

run_bench() {
    local label="$1"; shift
    local bench="$1"; shift
    if [ ! -x "$bench" ]; then
        echo ">> SKIP $label (not built: $bench)"
        return
    fi
    echo "==================================================================="
    echo ">> $label"
    echo "==================================================================="
    # one run at a time; the bench itself is single-process
    "$@" "$bench" -m "$MODEL" -t "$THREADS" -p "$PP" -n "$TG" -r "$REPS" 2>&1 \
        | grep -E '\| .* \|' || true
}

AVX2="$REPO_ROOT/llama.cpp/build-avx2/bin/llama-bench"
OV="$REPO_ROOT/llama.cpp/build-openvino/bin/llama-bench"
VK="$REPO_ROOT/llama.cpp/build-vulkan/bin/llama-bench"

run_bench "AVX2 native (CPU)" "$AVX2" env

if [ -x "$OV" ]; then
    # NOTE: llama-bench defaults to the OpenVINO CPU plugin. The GPU result is
    # only valid with GGML_OPENVINO_DEVICE=GPU explicitly set, as below.
    run_bench "OpenVINO CPU plugin" "$OV" env GGML_OPENVINO_DEVICE=CPU
    run_bench "OpenVINO GPU (iGPU)" "$OV" env GGML_OPENVINO_DEVICE=GPU
else
    echo ">> SKIP OpenVINO (not built)"
fi

run_bench "Vulkan (iGPU)" "$VK" env

echo "==================================================================="
echo ">> Done. Compare with results/benchmarks.md (run with -r 3 for tighter CI)."
