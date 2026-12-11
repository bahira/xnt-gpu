"""Pure-Python mirror of the CUDA kernel logic, checked against the CPU codec.

No GPU needed: this validates the *algorithm* the kernel implements (block
layout, 4-stream interleaving, nibble layout, exceptions) on real payloads
produced by the XENO codec. If this passes and the CUDA kernel disagrees on a
GPU, the bug is in the kernel, not in the format.

usage:
    XENO_REPO=../xeno-2765 python reference_decode.py [--trials N]
"""
import argparse
import os
import struct
import sys

import numpy as np

BLK = 16384
MASK = 0xFFFFFFFF
TOP = 1 << 24
BOT = 1 << 16

_repo = os.environ.get("XENO_REPO")
if _repo:
    sys.path.insert(0, _repo)
    sys.path.insert(0, os.path.join(_repo, "xeno_py"))


class RangeDec:
    """Line-for-line port of XenoRangeDec (uint32 wrapping, same normalisation)."""

    def __init__(self, buf, ln):
        self.low = 0
        self.rng = MASK
        self.code = 0
        self.buf = buf
        self.pos = 0
        self.len = ln
        for _ in range(4):
            b = int(buf[self.pos]) if self.pos < self.len else 0
            self.pos += 1
            self.code = ((self.code << 8) | b) & MASK

    def freq(self, total):
        self.rng //= total
        return ((self.code - self.low) & MASK) // self.rng

    def upd(self, cum, f):
        self.low = (self.low + cum * self.rng) & MASK
        self.rng = (self.rng * f) & MASK
        while True:
            if ((self.low ^ ((self.low + self.rng) & MASK)) & MASK) < TOP:
                pass
            elif self.rng < BOT:
                self.rng = (-self.low) & (BOT - 1)
            else:
                break
            b = int(self.buf[self.pos]) if self.pos < self.len else 0
            self.pos += 1
            self.code = ((self.code << 8) | b) & MASK
            self.rng = (self.rng << 8) & MASK
            self.low = (self.low << 8) & MASK


def decode_block(blk: bytes, has_mode: bool = True) -> np.ndarray:
    if has_mode:
        mode = int(blk[0])
        hdr = blk[8:]
    else:  # legacy xeno_compress_bf16 layout: the v7 block starts at offset 0
        mode = 0
        hdr = blk
    if mode == 2:  # raw
        return np.frombuffer(blk[8:8 + BLK * 2], dtype=np.uint16).copy()
    if mode == 0:  # v7
        lut = np.frombuffer(hdr[:16], dtype=np.uint8)
        n_exc, exc_off = struct.unpack_from("<II", hdr, 16)
        nib = hdr[28:28 + BLK // 2]
        sm = np.frombuffer(hdr[28 + BLK // 2:28 + BLK // 2 + BLK], dtype=np.uint8)
        ex = hdr[exc_off:]
    elif mode == 1:  # v7e, one range coder
        lut = np.frombuffer(hdr[:16], dtype=np.uint8)
        n_exc = struct.unpack_from("<H", hdr, 16)[0]
        freqs = np.frombuffer(hdr[20:52], dtype=np.uint16)
        rc_bytes = struct.unpack_from("<I", hdr, 52)[0]
        exc_off = struct.unpack_from("<I", hdr, 56)[0]
        cum = np.concatenate([[0], np.cumsum(freqs)]).astype(np.uint32)
        sym = np.zeros(4096, dtype=np.uint8)
        for s in range(16):
            sym[cum[s]:cum[s + 1]] = s
        rc = RangeDec(hdr[60:60 + rc_bytes], rc_bytes)
        nib = bytearray(BLK // 2)
        for p in range(BLK):
            v = rc.freq(4096)
            s = int(sym[min(v, 4095)])
            rc.upd(int(cum[s]), int(freqs[s]))
            if p & 1:
                nib[p >> 1] |= s << 4
            else:
                nib[p >> 1] = s
        sm = np.frombuffer(hdr[60 + rc_bytes:60 + rc_bytes + BLK], dtype=np.uint8)
        ex = hdr[exc_off:]
    else:  # mode 3: v7e, 4 range coders
        lut = np.frombuffer(hdr[:16], dtype=np.uint8)
        n_exc = struct.unpack_from("<H", hdr, 16)[0]
        freqs = np.frombuffer(hdr[20:52], dtype=np.uint16)
        rc_bytes = struct.unpack_from("<4I", hdr, 52)
        exc_off = struct.unpack_from("<I", hdr, 68)[0]
        cum = np.concatenate([[0], np.cumsum(freqs)]).astype(np.uint32)
        sym = np.zeros(4096, dtype=np.uint8)
        for s in range(16):
            sym[cum[s]:cum[s + 1]] = s
        sm = np.frombuffer(hdr[exc_off - BLK:exc_off], dtype=np.uint8)
        ex = hdr[exc_off:]
        smy = np.zeros((4, 4096), dtype=np.uint8)
        off = 0
        for k in range(4):
            rc = RangeDec(hdr[72 + off:72 + off + rc_bytes[k]], rc_bytes[k])
            off += rc_bytes[k]
            for i in range(4096):
                v = rc.freq(4096)
                s = int(sym[min(v, 4095)])
                rc.upd(int(cum[s]), int(freqs[s]))
                smy[k, i] = s
        nib = bytearray(BLK // 2)
        for j in range(BLK // 2):
            p0, p1 = 2 * j, 2 * j + 1
            nib[j] = int(smy[p0 & 3][p0 >> 2]) | (int(smy[p1 & 3][p1 >> 2]) << 4)
        nib = bytes(nib)

    out = np.empty(BLK, dtype=np.uint16)
    for e in range(BLK):
        nb = nib[(e >> 5) * 16 + (e & 15)]
        c = (nb & 15) if (e & 31) < 16 else (nb >> 4)
        s = int(sm[e])
        ev = int(lut[c])
        out[e] = ((s & 0x80) << 8) | (ev << 7) | (s & 0x7F)
    for k in range(n_exc):
        idx = struct.unpack_from("<H", ex, 3 * k)[0]
        exp_val = int(ex[3 * k + 2])
        s = int(sm[idx])
        out[idx] = ((s & 0x80) << 8) | (exp_val << 7) | (s & 0x7F)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()

    import xeno_py
    rng = np.random.default_rng(0)
    cases = []
    for trial in range(args.trials):
        w = (rng.standard_normal(BLK * 4) * (0.01 * (trial + 1))).astype(np.float32)
        w = (w.view(np.uint32) >> 16).astype(np.uint16)
        w[::97] = 0  # zeros and constant-exponent runs
        cases.append((f"best {trial}", xeno_py.compress_bf16, xeno_py.decompress_bf16, w, True))
    # force the other block modes: fixed v7 (legacy layout, no mode byte), and raw noise
    cases.append(("v7", xeno_py.compress_bf16_v7, xeno_py.decompress_bf16_v7, w, False))
    cases.append(("noise", xeno_py.compress_bf16, xeno_py.decompress_bf16,
                  rng.integers(0, 65536, BLK * 2, dtype=np.uint16), True))
    for label, compress, decompress, w, has_mode in cases:
        payload, off_bytes = compress(w)
        offsets = np.frombuffer(off_bytes, dtype=np.uint64)
        ref = decompress(payload, off_bytes, len(w))
        modes = []
        for b, off in enumerate(offsets):
            blk = payload[off:]
            modes.append(int(blk[0]) if has_mode else 0)
            got = decode_block(blk, has_mode)
            exp = ref[b * BLK:(b + 1) * BLK]
            if not np.array_equal(got, exp):
                bad = np.nonzero(got != exp)[0][:5]
                raise SystemExit(f"{label} block {b} mode {modes[-1]}: mismatch at {bad}")
        print(f"{label:8s}: {len(offsets)} blocks, modes {sorted(set(modes))}, all bit-exact")


if __name__ == "__main__":
    main()
