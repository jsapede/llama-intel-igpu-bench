# Reference benchmarks

Measured on the hardware and software below. Numbers are from `llama-bench`.

## Environment

- **CPU:** Intel Core i5-9500T (6 cores, AVX2 / FMA / F16C, **no AVX512**)
- **iGPU:** Intel UHD Graphics 630 (Gen9.5, CFL GT2), no dedicated VRAM
- **RAM:** 32 GB
- **OS:** Linux (Debian 13 trixie basis), Mesa 25.0.7 (ANV), OpenVINO 2026.5
- **llama.cpp:** `c1d3746` (1.1.0-dev)
- **Model:** `Qwen3-0.6B-Q8_0.gguf` (604 MiB, 596 M params)
- **Bench:** `llama-bench -m Qwen3-0.6B-Q8_0.gguf -t 2 -p 64 -n 32 -r 1`

## Results

| Backend | pp64 (t/s) | tg32 (t/s) |
|---|---:|---:|
| AVX2 native (CPU) | 93.29 | 25.28 |
| OpenVINO CPU plugin | 62–81 | 6.78 |
| OpenVINO GPU (iGPU) | 169.73 | 12.52 |
| Vulkan (iGPU, ANV) | 79.34 | 8.90 |

`pp64` = prompt processing / prefill (compute-bound, parallel).
`tg32` = text generation / decode (memory-bandwidth/latency-bound, sequential).

## Raw output (representative)

### OpenVINO GPU

```
| qwen3 0.6B Q8_0 | 604.15 MiB | 596.05 M | OPENVINO | -1 | 2 | pp64 | 169.73 ± 0.00 |
| qwen3 0.6B Q8_0 | 604.15 MiB | 596.05 M | OPENVINO | -1 | 2 | tg32 |  12.52 ± 0.00 |
```

### Vulkan

```
ggml_vulkan: 0 = Intel(R) UHD Graphics 630 (CFL GT2) (Intel open-source Mesa driver) | uma: 1 | rebar: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 32 | shared memory: 65536 | int dot: 0 | matrix cores: none
| qwen3 0.6B Q8_0 | 604.15 MiB | 596.05 M | Vulkan | -1 | 2 | pp64 | 79.34 ± 0.00 |
| qwen3 0.6B Q8_0 | 604.15 MiB | 596.05 M | Vulkan | -1 | 2 | tg32 |  8.90 ± 0.00 |
```

### AVX2 native

```
| qwen3 0.6B Q8_0 | 604.15 MiB | 596.05 M | CPU | -1 | 2 | pp64 | 93.29 ± ... |
| qwen3 0.6B Q8_0 | 604.15 MiB | 596.05 M | CPU | -1 | 2 | tg32 | 25.28 ± ... |
```

## Interpretation

- **Prefill:** OpenVINO GPU is ~82 % faster than AVX2 (169.73 vs 93.29 t/s).
  Vulkan prefill (79.34) is *below* AVX2 — the ANV path does not exploit the iGPU
  for dense matmul on Gen9.5 as well as OpenVINO does.
- **Decode:** AVX2 is the fastest (25.28 t/s). OpenVINO GPU (12.52) is 2× slower,
  Vulkan (8.90) 2.8× slower. Sequential decode is bound by weight re-reads; the
  abstraction and shared-memory iGPU add latency.
- **Vulkan verdict:** no advantage on this hardware. Kept for reference.
- **OpenVINO CPU plugin:** worst of the three — OpenVINO overhead without hardware
  benefit. Use AVX2-native instead when staying on CPU.

## Caveats

- Single run (`-r 1`), 2 threads, one small model. For publishable numbers use
  `-r 3`+ and a larger model (`-p 512 -n 128`).
- Larger models shift absolute t/s but not the structural prefill/decode split on
  this iGPU generation.
- Mesa/ANV on Gen9.5 exposes `int dot: 0` and no matrix cores, which caps Vulkan
  on quantised matmul.
