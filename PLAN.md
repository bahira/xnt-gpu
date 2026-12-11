# Plan: GPU compressed-space inference for `.xnt`

Each milestone has an acceptance test that runs on a Tesla T4 (`sm_75`).
Never claim a milestone without the test output.

## M1 - block-parallel decode (this repo)

- [x] CUDA kernel : v7 / v7e / raw block decode, one CUDA block per XENO block
- [x] Python harness : CPU reference vs CUDA, value by value
- [ ] T4 run : `PASS : N values bit-exact` (notebook `T4_verify.ipynb`)
- [ ] throughput reported GPU vs CPU on the same shard

**Acceptance:** zero mismatches on a full real shard; GPU throughput recorded.

## M2 - fused decode + GEMV

- Decode a block into shared memory, multiply by the input vector, accumulate.
- Keep the weight tile in shared memory only: no dense matrix in VRAM.
- **Acceptance:** `y` matches a dense BF16 matmul within a documented tolerance
  (accumulation order differs), and peak VRAM stays at one block per CUDA block.

## M3 - `nn.Linear` module for PyTorch

- `XntLinear` that owns `.xnt` shards and does a forward pass on GPU.
- **Acceptance:** swap it into a small transformer, compare logits against BF16.

## M4 - layer-level offload

- Keep only the active layer decoded, stream the next shard while computing.
- **Acceptance:** peak VRAM below one full layer, tokens/s measured.

## Risks

- The range decoder is serial per stream: if block-level parallelism is not
  enough on T4, M2 will be memory-bound and slower than dense BF16.
- Exception handling and the mode-0 nibble layout are the two most likely bug
  sources; the verify harness catches both.
