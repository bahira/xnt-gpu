"""Verify the CUDA XENO block decoder against the CPU codec on a real .xnt shard.

usage:
    python verify_decode.py <shard.xnt> [--tensor NAME] [--blocks N] [--lib PATH]

Requires:
  - the xeno-2765 repo importable (`qwen4_xnt`, `xeno_py`): set XENO_REPO or PYTHONPATH
  - libxnt_decode.so built for this GPU (see the notebook / README)

Every block is decoded twice (CPU reference, CUDA) and compared value by value.
A single mismatch fails the run.
"""
import argparse
import ctypes
import os
import sys
import time

import numpy as np

BLK = 16384

_repo = os.environ.get("XENO_REPO")
if _repo:
    sys.path.insert(0, _repo)
    sys.path.insert(0, os.path.join(_repo, "xeno_py"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard")
    ap.add_argument("--tensor", default=None, help="tensor name (default: the largest bf16 tensor)")
    ap.add_argument("--blocks", type=int, default=0, help="limit to the first N blocks (0 = all)")
    ap.add_argument("--lib", default="./libxnt_decode.so")
    args = ap.parse_args()

    import qwen4_xnt
    import xeno_py

    fp, mm, mv, entries, body_off = qwen4_xnt._open_shard(args.shard)
    try:
        cands = [e for e in entries if e.get("method") == "bf16"]
        assert cands, "no BF16 tensor in this shard"
        if args.tensor:
            e = next(x for x in cands if x["name"] == args.tensor)
        else:
            e = max(cands, key=lambda x: x["n"])
        lo = body_off + e["offset"]
        payload = np.frombuffer(mv[lo:lo + e["payload_len"]], dtype=np.uint8)
        off_bytes = mv[lo + e["payload_len"]:lo + e["payload_len"] + e["off_len"]]
        n = e["n"]
        offsets = np.frombuffer(off_bytes, dtype=np.uint64)
        nblk = len(offsets)
        nb = min(args.blocks, nblk) if args.blocks else nblk
        print(f"tensor : {e['name']}")
        print(f"shape  : {e['shape']} | {n} elements | {nblk} blocks | payload {len(payload)/1e6:.1f} MB")

        t0 = time.perf_counter()
        cpu = xeno_py.decompress_bf16(payload, off_bytes, n)
        t_cpu = time.perf_counter() - t0

        lib = ctypes.CDLL(args.lib)
        lib.xnt_decode_blocks.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int]
        lib.xnt_decode_blocks.restype = ctypes.c_int
        gpu = np.zeros(nb * BLK, dtype=np.uint16)
        modes = np.zeros(nb, dtype=np.uint8)
        payload_c = np.array(payload, dtype=np.uint8, copy=True)      # mmap slices can be unaligned
        off_c = np.array(offsets[:nb], dtype=np.uint64, copy=True)     # uint64 needs 8-byte alignment
        # The kernel takes DEVICE pointers: the buffers must live in GPU memory.
        # (Passing host pointers "worked" only as an illegal access reported late.)
        import torch
        payload_d = torch.from_numpy(payload_c).cuda()
        off_d = torch.from_numpy(off_c).cuda()
        gpu_d = torch.empty(nb * BLK, dtype=torch.uint16, device="cuda")
        modes_d = torch.empty(nb, dtype=torch.uint8, device="cuda")
        t0 = time.perf_counter()
        rc = lib.xnt_decode_blocks(payload_d.data_ptr(), off_d.data_ptr(),
                                   gpu_d.data_ptr(), modes_d.data_ptr(), nb)
        torch.cuda.synchronize()
        t_gpu = time.perf_counter() - t0
        gpu = gpu_d.cpu().numpy()
        modes = modes_d.cpu().numpy()
        assert rc == 0, f"kernel failed with {rc}"

        ref = cpu[:min(n, nb * BLK)]
        got = gpu[:len(ref)]
        bad = np.nonzero(got != ref)[0]
        hist = {int(m): int(c) for m, c in zip(*np.unique(modes, return_counts=True))}
        gb = nb * BLK * 2 / 1e9
        print(f"modes  : {hist}  (0=v7, 1=v7e, 2=raw)")
        print(f"CPU    : {t_cpu:6.2f}s ({gb/t_cpu:5.3f} GB/s)")
        print(f"CUDA   : {t_gpu:6.2f}s ({gb/t_gpu:5.3f} GB/s)")
        if len(bad):
            i = int(bad[0])
            print(f"FAIL   : {len(bad)} / {len(ref)} mismatches, first at {i}: gpu={got[i]:#06x} cpu={ref[i]:#06x}")
            sys.exit(1)
        print(f"PASS   : {len(ref)} values bit-exact over {nb} blocks")
    finally:
        qwen4_xnt._close_mmap(mv, mm, fp)


if __name__ == "__main__":
    main()
