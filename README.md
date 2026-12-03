# llama.cpp on an Intel iGPU — CPU vs OpenVINO vs Vulkan

A reproducible recipe to build and benchmark `llama.cpp` on a plain Linux
machine with an **Intel iGPU (Gen9.5 / UHD 630 class)**, comparing three
backends on the same model and hardware:

- **AVX2-native CPU** — the reference. Best token generation on this class of CPU.
- **OpenVINO** — runs on the iGPU (or CPU plugin). Best prompt processing.
- **Vulkan** — runs on the iGPU through Mesa ANV.

No containers, no hypervisor. Everything here is generic Linux (Debian/Ubuntu
packages); package names may differ slightly on other distributions.

## TL;DR — measured results

`llama.cpp c1d3746`, `Qwen3-0.6B Q8_0`, 2 threads, `llama-bench -p 64 -n 32 -r 1`:

| Backend | pp64 (prefill, t/s) | tg32 (decode, t/s) |
|---|---:|---:|
| AVX2 native (CPU) | 93.29 | **25.28** |
| OpenVINO CPU plugin | ~62–81 | 6.78 |
| OpenVINO GPU (iGPU) | **169.73** | 12.52 |
| Vulkan (iGPU, ANV) | 79.34 | 8.90 |

**Verdict**

- **Prefill (prompt processing):** OpenVINO GPU wins by ~82 % over AVX2. Best for
  RAG, batch summarisation, classification — workloads with a big prompt and a
  small answer.
- **Decode (token generation):** AVX2-native CPU wins, ~2× faster than OpenVINO
  GPU and ~2.8× faster than Vulkan. This is what dominates interactive chat.
- **Vulkan** brings nothing on this hardware: neither prefill nor decode beats the
  existing options.

There is no single "hybrid" mode inside one `llama.cpp` process: layer split
(`-sm layer`) distributes layers, not phases, so decode stays bound by the iGPU.
The practical hybrid is **two servers** (GPU for batch, AVX2 for chat) behind a
router. See `COOKBOOK.md`.

## What is `pp` and `tg`?

`llama-bench` measures two distinct phases:

- **`pp` (prompt processing / prefill)** — the model swallows N input tokens in one
  big parallel matmul. Compute-dense, loves parallel units (GPU).
- **`tg` (text generation / decode)** — the model emits N tokens one by one, each
  depending on the previous. Sequential, limited by memory bandwidth and latency.

In chat, `tg` dominates what the user feels. On this iGPU class, the CPU wins `tg`.

## Quick start

```bash
git clone https://github.com/jsapede/llama-intel-igpu-bench.git
cd llama-intel-igpu-bench

# 1. System deps (Debian/Ubuntu)
sudo ./scripts/install-deps-base.sh
sudo ./scripts/install-deps-vulkan.sh    # Vulkan/Mesa + glslc + SPIR-V
sudo ./scripts/install-deps-openvino.sh  # OpenCL headers + Level Zero loader + clinfo

# 2. Build the three backends (installs llama.cpp under ./llama.cpp)
./scripts/build-avx2.sh
./scripts/build-openvino.sh     # needs Intel OpenVINO runtime, see script header
./scripts/build-vulkan.sh

# 3. Download a small test model and benchmark all backends
./scripts/get-model.sh
./scripts/benchmark.sh
```

Each script is self-contained and documents its own prerequisites at the top.

## Repository layout

```
.
├── README.md
├── COOKBOOK.md                 # step-by-step, why each choice, driver notes
├── results/
│   └── benchmarks.md           # full measured tables + hardware
└── scripts/
    ├── install-deps-base.sh    # compilers, cmake, ninja
    ├── install-deps-vulkan.sh  # vulkan loader, Mesa drivers, glslc, spirv
    ├── install-deps-openvino.sh# OpenCL headers, Level Zero loader, clinfo
    ├── build-avx2.sh
    ├── build-openvino.sh
    ├── build-vulkan.sh
    ├── get-model.sh
    ├── benchmark.sh
    └── run-server.sh           # llama-server launcher for both backends
```

## Hardware used for the reference numbers

- CPU: Intel i5-9500T (6 cores, AVX2 / FMA / F16C, **no AVX512**)
- iGPU: Intel UHD Graphics 630 (Gen9.5, CFL GT2)
- RAM: 32 GB, 2 threads used for benchmarking
- Kernel: Linux 6.x, Mesa 25.0.7 (ANV), OpenVINO 2026.5

Results scale with memory bandwidth and core count, but the prefill/decode
trade-off between CPU and iGPU is structural on this generation.

## License

GNU General Public License v3.0 — see `LICENSE`.
