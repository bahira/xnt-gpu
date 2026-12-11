# xeno-gpu

Compressed-space GPU inference for XENO `.xnt` weights.

**Status: M1 prototype.** The CUDA block decoder is written and reviewed, but has
not been run on a GPU by its author (no CUDA hardware in the authoring
environment). Treat every result as unverified until the T4 notebook says PASS.

## Why

The CPU path (`XenoInfLinear`, AVX2) computes from compressed BF16 weights without
materialising the dense matrix, but it is CPU-only. The goal here is the same idea
on GPU: decode `.xnt` blocks in parallel on the GPU, then fuse the multiply into
the decoded tile so a full weight matrix never exists in VRAM.

## How it works

- A `.xnt` BF16 tensor is a list of independent XENO blocks (16 384 values each),
  with a `uint64` offset per block.
- One CUDA block handles one XENO block:
  - mode 1 (`v7e`): 4 range-coded streams -> 4 threads decode them serially,
    then the block unpacks in parallel,
  - mode 0 (`v7`): fixed 4-bit codes, direct unpack,
  - mode 2 (`raw`): straight copy.
- Parallelism is across blocks (thousands), not inside the range coder.

## Quick start (T4 Colab)

Open `notebooks/T4_verify.ipynb`, set the runtime to GPU (T4), Run all. It clones
`xeno-2765`, downloads one real `.xnt` shard, builds the kernel for `sm_75`, and
compares every decoded value against the CPU codec.

## Build

```bash
nvcc -O3 -arch=sm_75 --shared -Xcompiler -fPIC kernels/xnt_decode.cu -o libxnt_decode.so
XENO_REPO=../xeno-2765 python tests/verify_decode.py ./model-00033-of-00033.safetensors.xnt
```

## Honest limits

- Not executed on a GPU yet: the T4 notebook is the first test.
- Only single-tensor decode; no fused GEMV, no PyTorch module yet.
- Decoding still happens block by block; the gain is that the dense tensor is
  never materialised and the decode runs on the GPU.
- The range decoder is serial per stream, so throughput depends on having many
  blocks in flight (it does: a 35B model has millions).

## Roadmap

See [PLAN.md](PLAN.md).
