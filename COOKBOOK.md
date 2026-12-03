# Cookbook — building and benchmarking llama.cpp on an Intel iGPU

This is the detailed, step-by-step companion to the `README.md`. It explains
*why* each choice is made, what to watch for, and how to reproduce the numbers.
Commands target Debian 13 / Ubuntu 24.04 and similar; adjust package names for
other distributions.

All paths are relative to the repository root unless stated otherwise.

---

## 0. Concepts you need before starting

### 0.1 Prefill vs decode

Every transformer inference has two phases:

- **Prefill / prompt processing (`pp`)** — process the whole prompt at once. One
  large matmul, fully parallel. Throughput here is a *compute* problem, so a GPU
  helps a lot.
- **Decode / text generation (`tg`)** — emit tokens one at a time, each new token
  depends on the previous one. This is a *memory-bandwidth and latency* problem:
  every token forces a full re-read of the model weights. On a small iGPU with
  shared system memory and an abstraction layer (OpenVINO) on top, this is slower
  than a plain AVX2 CPU path.

For interactive chat, `tg` dominates the perceived speed. For batch/RAG, `pp`
dominates the total time.

### 0.2 Why an iGPU is not automatically faster

An Intel UHD 630-class iGPU shares the system RAM and has no dedicated VRAM. It
also lacks matrix cores and, on Gen9.5, the int8 "dot" shader instruction. So the
iGPU only wins where the workload is embarrassingly parallel (prefill). For
sequential decode it loses to the CPU.

### 0.3 Which backends exist in llama.cpp

| CMake flag | Backend | Runs on |
|---|---|---|
| _(none)_ | CPU (AVX2/AVX512 auto-detected) | CPU |
| `-DGGML_OPENVINO=ON` | OpenVINO | CPU or iGPU (`GGML_OPENVINO_DEVICE`) |
| `-DGGML_VULKAN=ON` | Vulkan | iGPU via Mesa ANV |

Each backend is a **separate build directory**; they do not conflict.

---

## 1. Base build dependencies

```bash
sudo ./scripts/install-deps-base.sh
```

This installs `build-essential`, `cmake`, `ninja-build`, `git`, `libcurl4-openssl-dev`,
`libssl-dev`, `pkg-config`.

---

## 2. AVX2-native CPU build (the reference)

```bash
./scripts/build-avx2.sh
```

What it does:

- clones `ggml-org/llama.cpp` (shallow) into `./llama.cpp` if absent,
- configures `build-avx2` with `-DCMAKE_BUILD_TYPE=Release` and `-DLLAMA_CURL=OFF`,
- compiles with `-j$(nproc)`.

On an AVX2 CPU (Haswell and newer, no AVX512), llama.cpp auto-selects AVX2/FMA/F16C.
Nothing to tune in the CMake flags; the `ggml-cpu` variant is chosen at runtime
from the detected ISA.

Binaries land in `./llama.cpp/build-avx2/bin/`.

---

## 3. Vulkan build (iGPU via Mesa)

### 3.1 Dependencies

```bash
sudo ./scripts/install-deps-vulkan.sh
```

This installs:

- `libvulkan-dev`, `vulkan-tools` — Vulkan loader and diagnostics,
- `mesa-vulkan-drivers` — the Intel ANV driver (`libvulkan_intel.so`) plus
  `intel_icd.json`,
- `glslc`, `glslang-tools`, `spirv-headers` — shader compiler and SPIR-V headers.

### 3.2 Verify the iGPU is visible

```bash
vulkaninfo --summary | grep -E 'deviceName|driverInfo'
```

Expected on a UHD 630:

```
deviceName  = Intel(R) UHD Graphics 630 (CFL GT2)
driverInfo  = Mesa 25.0.7-...
```

If you only see `llvmpipe`, the ANV ICD is missing or `/dev/dri` is not accessible.

### 3.3 The SPIRV-Headers CMake trap (important)

`llama.cpp`'s Vulkan CMake asks for a package config file named
`SPIRV-HeadersConfig.cmake`. **Debian ships the headers (`/usr/include/spirv`) but
not that CMake config.** The build then fails with:

```
CMake Error at ggml/src/ggml-vulkan/CMakeLists.txt:14 (find_package):
  Could not find a package configuration file provided by "SPIRV-Headers"
```

`build-vulkan.sh` fixes this by writing a minimal config in
`/usr/local/lib/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake` that exposes the
system include dir as an `INTERFACE IMPORTED` target. This is safe and local; it
does not patch llama.cpp. See the script — the config file is generated inline
with a comment explaining the reason.

### 3.4 Build

```bash
./scripts/build-vulkan.sh
```

Note: the Vulkan build generates **~790 shader variants** with `glslc`; on two
cores it takes a while. That is normal.

---

## 4. OpenVINO build (CPU or iGPU)

OpenVINO needs its runtime installed separately (Intel's archive or your distro's
package). The script expects the environment variable `OpenVINO_DIR` to point at
the CMake config directory, e.g.:

```bash
export OpenVINO_DIR=/opt/intel/openvino/runtime/cmake
source /opt/intel/openvino/setupvars.sh
./scripts/build-openvino.sh
```

Then run with the device selector:

```bash
GGML_OPENVINO_DEVICE=GPU ./llama.cpp/build-openvino/bin/llama-bench ...
GGML_OPENVINO_DEVICE=CPU ./llama.cpp/build-openvino/bin/llama-bench ...
```

`--list-devices` shows what OpenVINO sees:

```
OPENVINO0: GGML_OPENVINO_DEVICE=CPU ... i5-9500T
OPENVINO1: GGML_OPENVINO_DEVICE=GPU ... Intel(R) UHD Graphics 630 (iGPU)
```

### 4.1 If the iGPU is not listed (Gen9.5 / legacy hardware)

On Kabylake/CoffeeLake-class iGPUs (Gen9/9.5), the *current* Intel compute runtime
drops support. You need the **legacy1** driver stack:

- `libigdrcl_legacy1.so` (OpenCL, provides `intel_legacy1.icd`),
- `libze_intel_gpu_legacy1.so.1.x` (Level Zero),
- `libigdgmm12`, `intel-igc-core`, `intel-igc-opencl`.

Some distro packages or the Frigate image bundle these. After installing, verify:

```bash
clinfo | grep -E 'Platform Name|Device Name'
```

You must see `Intel(R) UHD Graphics 630`. If `clinfo` reports
`Number of platforms 0`, the ICD is missing.

### 4.2 Container/VM caveat (optional, not required for bare metal)

If you run inside an LXC container and `openvino.Core()` segfaults in
`ov::get_proc_type_table()`, the cause is the container runtime virtualising
`/sys/devices/system/cpu` inconsistently. A host-aligned CPU topology (or
unmounting the virtualised `system/cpu` inside the container) resolves it. This
does not apply to bare-metal installs described here.

---

## 5. Getting a test model

```bash
./scripts/get-model.sh
```

Downloads `Qwen3-0.6B-Q8_0.gguf` (~604 MB) into `./models/`. Any GGUF works; the
small model keeps benchmarks fast and comparable across backends.

---

## 6. Benchmarking

```bash
./scripts/benchmark.sh
```

Runs `llama-bench -m models/Qwen3-0.6B-Q8_0.gguf -t 2 -p 64 -n 32 -r 1` on each
built backend and prints a combined table.

Useful flags to know:

| flag | meaning |
|---|---|
| `-p 64` | prompt tokens for the prefill test |
| `-n 32` | generated tokens for the decode test |
| `-t 2` | CPU threads (match your physical cores / leave headroom) |
| `-r 1` | repetitions; use `-r 3` for a confidence interval |
| `-ngl N` | layers offloaded to GPU (Vulkan / OpenVINO GPU) |
| `-fa` | flash attention (may help on some backends) |

### 6.1 Practical measurement hygiene

- Run **one benchmark at a time**. Concurrent `llama-bench` runs saturate RAM and
  swap, producing garbage and a process stuck in `D` (uninterruptible I/O wait).
- Check free memory first: `free -m`. A 7B Q4 needs ~4.5 GB just for weights.
- `-r 1` is fast but noisy; `-r 3` or `-r 5` for publishable numbers.
- If a run hangs, verify no other `llama-bench` is alive: `pgrep -af llama-bench`.

---

## 7. Running a server (the real "hybrid")

There is **no** "prefill on GPU, decode on CPU" mode inside one process. `-sm layer`
splits layers, not phases, so decode is still bound by whichever device holds the
layers. The pragmatic hybrid:

```bash
# Batch/RAG endpoint: GPU, wins prefill
GGML_OPENVINO_DEVICE=GPU ./llama.cpp/build-openvino/bin/llama-server \
  -m models/your-model.gguf --jinja -c 8192 --host 0.0.0.0 --port 8081

# Chat endpoint: AVX2, wins decode
./llama.cpp/build-avx2/bin/llama-server \
  -m models/your-model.gguf --jinja -c 8192 --host 0.0.0.0 --port 8080
```

Put a router (nginx, or an app-level switch keyed on endpoint / prompt size) in
front. `scripts/run-server.sh` launches either one.

### 7.1 Tool calling / MCP

`llama-server` supports OpenAI-style tool calling via `--jinja`, using the chat
template embedded in the GGUF. For models with a native tool-call template
(Qwen2.5-Instruct, Qwen3, Mistral, Hermes-style) this works out of the box. Test
with a real request before relying on it; some repacked GGUFs ship a stripped
template and need `--chat-template-file`.

---

## 8. Choosing a model for a 16 GB machine on AVX2

Rule of thumb (weights only, add ~1–3 GB for KV cache):

- **7B Q4_K_M ≈ 4.4 GB** — comfortable, good tool calling. Recommended default.
- **14B Q4_K_M ≈ 8.4 GB** — fits 16 GB with a modest context, better quality, slower.
- **Prefers text-generation models, not VLMs**, for MCP: a vision model (e.g. a
  `*-image-text-to-text` VLM) wastes memory on a vision tower you don't use.

Expect decode on the i5-9500T-class CPU (AVX2, no AVX512): ~3–5 t/s for a 7B Q4,
~2–3 t/s for a 14B Q4 — fine for short tool-call turns, slow for free chat.

---

## 9. Reproducing the published numbers

```bash
./scripts/build-avx2.sh
./scripts/build-vulkan.sh
./scripts/build-openvino.sh      # with OpenVINO runtime + legacy1 drivers if Gen9.5
./scripts/get-model.sh
./scripts/benchmark.sh 2>&1 | tee results/local-run.txt
```

Then compare with `results/benchmarks.md`.

---

## 10. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `Number of platforms 0` in `clinfo` | no ICD | install the ICD for your GPU gen |
| `Core().available_devices` lacks GPU | driver/ICD missing or topology | install legacy drivers, check `/dev/dri` |
| CMake `Could not find SPIRV-Headers` | Debian lacks the config | `build-vulkan.sh` writes it |
| CMake `Could NOT find OpenCL` | OpenCL -dev headers missing | `sudo ./scripts/install-deps-openvino.sh` |
| CLI ignores `-p`/`-n`/`--reasoning-*` in a wrapper | `setupvars.sh` runs `shift` on the caller's params | source it inside a function (the scripts here do) |
| `llama-bench` OpenVINO numbers look like CPU | OpenVINO defaults to the CPU plugin | set `GGML_OPENVINO_DEVICE=GPU` explicitly |
| `-no-cnv` rejected as invalid | flag removed upstream | use `-st` / `--single-turn` |
| bench hangs, process in `D` | RAM exhausted by concurrent runs | kill all `llama-bench`, run one |
| `vulkaninfo` shows only `llvmpipe` | ANV ICD not loaded | install `mesa-vulkan-drivers`, check `/dev/dri` perms |

## 11. Reasoning / thinking tokens

Models that emit `<think>` blocks produce a reasoning channel. It is **test-time
compute**: extra forward passes used as a scratchpad, not a faithful
explanation. It helps multi-step tasks (arithmetic, planning, disambiguation,
choosing among many close tools) and costs latency plus tokens.

It does **not** help direct tasks such as a plain tool call. Measured on a
1.7B home-automation model, tool-call requests produced **0/5 reasoning blocks**
and identical token counts/latency with or without the budget flag.

Control flags (this llama.cpp build):

```bash
--reasoning-budget 0        # no thinking at all (immediate end)
-rea off                    # disable the reasoning channel in chat
--reasoning-format none     # does NOT disable thinking: leaves tags in content
```

`llama-cli` shows thinking as `[Start thinking]`; `llama-server` puts it in
`reasoning_content` and leaves `content` clean (`--reasoning-format deepseek`).

## 12. Warm measurement

For representative numbers, warm up first (one request) and chain several
phrases; a single cold request mostly measures first-token and template cost.
Use `-r 3` or more in `llama-bench` and run one backend at a time.
