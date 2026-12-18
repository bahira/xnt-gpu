<div align="center">

# `xnt-gpu` (`xeno-gpu`)

**CUDA `.xnt` Block-Parallel Decoder & Compressed-Space GPU Inference Foundations (`sm_75`)**

[![CI](https://github.com/bahira/xnt-gpu/actions/workflows/xnt_gpu_ci.yml/badge.svg)](https://github.com/bahira/xnt-gpu/actions/workflows/xnt_gpu_ci.yml)
[![T4 Verified](https://img.shields.io/badge/Tesla%20T4-M1%20Bit--Exact%20(3.9%C3%97)-76b900?logo=nvidia&logoColor=white)](#verified-status)
[![Colab](https://img.shields.io/badge/Colab-T4__verify.ipynb-f9ab00?logo=googlecolab&logoColor=white)](notebooks/T4_verify.ipynb)
[![License](https://img.shields.io/badge/License-AGPLv3%20%2F%20Commercial-blue.svg)](LICENSE-COMMERCIAL.md)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[XENO Core (`bahira/xeno`)](https://github.com/bahira/xeno)** · **[Interactive Hub](https://bahira.github.io/xeno/)** · **[Quickstart (T4)](#quickstart-t4-colab)** · **[Architecture](#how-it-works)** · **[Honest Limits](#honest-limits)** · **[Roadmap](PLAN.md)**

<br/>

<img src="docs/dashboard.svg" alt="bahira/xnt-gpu Verified Tesla T4 Telemetry Dashboard" width="900"/>

</div>

Compressed-space GPU decoding and inference scaffolding for XENO `.xnt` `BF16` checkpoints on NVIDIA CUDA (`sm_75+`).

---

## Verified Status

- **M1 verified bit-exact on Tesla T4 (`sm_75`):** `kernels/xnt_decode.cu` decodes **16,777,216 `BF16` values** over **1,024 mode-1 (`v7e`) blocks** bit-identically against the CPU reference codec in **`0.09 s` on GPU vs `0.36 s` on CPU (`3.9×`)**.
- **Mode 3 shared-memory occupancy patch (`62f19d6`, `e9e571c`):** Packed the 4 range-decoder streams into `8 KB` shared with `nib` (`~28 KB → ~12 KB/block`, raising theoretical T4 occupancy from `2` to `~5` blocks/SM). Packing index math passed across all `16,384/16,384` positions in Python and compiled with `g++` stubs; **`notebooks/T4_verify.ipynb` cell `5c` adds the mode-3 timing benchmark awaiting a live T4 run**.

---

## Why & How It Works

The CPU path (`XenoInfLinear`, `AVX2`) operates on compressed `BF16` weights without materializing a dense weight matrix, but runs on CPU only. `xnt-gpu` brings block-parallel `.xnt` decoding directly to CUDA:

- A `.xnt` `BF16` tensor stores independent **16,384-weight XENO blocks** indexed by a `uint64` byte-offset table.
- **One CUDA block handles one XENO block:**
  - **Mode 0 (`v7`):** fixed 4-bit exponent codes, parallel warp unpack.
  - **Mode 1 (`v7e`):** 4 independent range-coded streams decoded per block and unpacked in parallel.
  - **Mode 2 (`raw`):** straight copy for incompressible blocks.
  - **Mode 3:** packed shared-memory 4-stream unpack targeting higher SM occupancy on T4.
- Parallelism scales across blocks (hundreds to millions of blocks per model checkpoint), rather than splitting a single serial range stream.

---

## Quickstart (T4 Colab) & Local Build

Open [`notebooks/T4_verify.ipynb`](notebooks/T4_verify.ipynb) in Google Colab with a **Tesla T4** runtime and run all cells. It clones [`bahira/xeno`](https://github.com/bahira/xeno), downloads a real `.xnt` shard, compiles `kernels/xnt_decode.cu` for `sm_75`, verifies every decoded value against the CPU codec (running `compute-sanitizer` automatically on failure), and inventories tensor modes in cell `5c`.

```bash
nvcc -O3 -arch=sm_75 --shared -Xcompiler -fPIC kernels/xnt_decode.cu -o libxnt_decode.so
XENO_REPO=../XENO-2765 python tests/verify_decode.py ./model-00033-of-00033.safetensors.xnt
```

| File | Role |
| :--- | :--- |
| [`kernels/xnt_decode.cu`](kernels/xnt_decode.cu) | Block-parallel `.xnt` decoder (modes `0`, `1`, `2`, `3`) targeting `sm_75` |
| [`kernels/xeno_gemv_v5.cu`](kernels/xeno_gemv_v5.cu) | Prototype compressed GEMV kernel (work in progress toward M2) |
| [`tests/verify_decode.py`](tests/verify_decode.py) & [`tests/reference_decode.py`](tests/reference_decode.py) | Value-by-value CPU vs CUDA verification harness (`np.array(..., copy=True)` aligned buffers) |
| [`xeno_linear.py`](xeno_linear.py) | Early PyTorch `XntLinear` module scaffolding toward M3 |
| [`notebooks/T4_verify.ipynb`](notebooks/T4_verify.ipynb) | Reproducible Colab T4 notebook + `compute-sanitizer` probe + cell `5c` mode survey |

---

## Honest Limits

- **Scope proven so far:** Only single-tensor Mode 1 (`v7e`) decode has been timed and verified bit-exact on a real Tesla T4 (`0.09 s` GPU vs `0.36 s` CPU over `1,024` blocks).
- **Mode 3 measured on T4 (2026-12-18):** bit-exact in both modes (0/16,777,216 mismatched values) and **5.62x faster than mode 1** (3.858 vs 0.687 GB/s, 1024 blocks) - the occupancy patch delivers more than the ~2.5x it predicted. Fixed in 01bfd4b: the unpack assigned the right stream symbols to the wrong weights (the v7 nibble layout is interleaved by 16).
- **No fused PyTorch GEMV verified yet:** Fused tile GEMV (`M2`, `kernels/xeno_gemv_v5.cu`), `XntLinear` (`M3`), and layer offload (`M4`) are not yet accepted on T4.
- **Range-coder concurrency:** Because each range stream decodes serially, throughput requires high block counts in flight (tens of thousands+ across multi-shard checkpoints).

---

## Roadmap & License

- **Milestones & Acceptance Criteria:** See [`PLAN.md`](PLAN.md).
- **License:** Dual-licensed under AGPLv3 or Commercial License — see [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md) and **[Ko-fi (`ko-fi.com/bahira`)](https://ko-fi.com/bahira)**.
