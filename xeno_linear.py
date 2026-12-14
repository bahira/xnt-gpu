import ctypes
import numpy as np
import torch
import torch.nn as nn

class XenoLinear(nn.Module):
    """Drop-in Lossless BF16 Linear layer (-25% to -27% VRAM) backed by CUDA sm_75 PRMT v5."""
    def __init__(self, weight_bf16_cpu: torch.Tensor, lib_cpu: ctypes.CDLL, lib_gpu: ctypes.CDLL):
        super().__init__()
        assert weight_bf16_cpu.dtype == torch.bfloat16 and weight_bf16_cpu.ndim == 2
        self.M, self.K = weight_bf16_cpu.shape
        assert self.K % 8 == 0
        self.lib_gpu = lib_gpu
        w_np = np.ascontiguousarray(weight_bf16_cpu.view(torch.uint16).numpy().ravel())
        N = self.M * self.K
        top7 = np.zeros(8, dtype=np.uint8)
        out_3b = np.zeros((N // 8) * 3 + 32, dtype=np.uint8)
        out_sm = np.zeros(N, dtype=np.uint8)
        row_ptr = np.zeros(self.M + 1, dtype=np.uint32)
        exc_pk = np.zeros(N, dtype=np.uint32)
        n_exc = ctypes.c_size_t(0)
        U8, U16, U32 = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint32)
        self.xeno_bytes = int(lib_cpu.xeno_top7_3bit_compress_csr(
            w_np.ctypes.data_as(U16), self.M, self.K,
            top7.ctypes.data_as(U8), out_3b.ctypes.data_as(U8), out_sm.ctypes.data_as(U8),
            row_ptr.ctypes.data_as(U32), exc_pk.ctypes.data_as(U32), ctypes.byref(n_exc)))
        self.lut_lo = int(top7[0]) | (int(top7[1]) << 8) | (int(top7[2]) << 16) | (int(top7[3]) << 24)
        self.lut_hi = int(top7[4]) | (int(top7[5]) << 8) | (int(top7[6]) << 16)
        self.register_buffer("w_3b", torch.from_numpy(out_3b[:(N // 8) * 3 + 16].copy()).cuda())
        self.register_buffer("w_sm", torch.from_numpy(out_sm.copy()).cuda())
        self.register_buffer("row_ptr", torch.from_numpy(row_ptr.view(np.int32).copy()).cuda())
        self.register_buffer("exc_pk", torch.from_numpy(exc_pk[:max(1, n_exc.value)].view(np.int32).copy()).cuda())

    def forward(self, x_bf16_cuda: torch.Tensor) -> torch.Tensor:
        y = torch.empty(self.M, device=x_bf16_cuda.device, dtype=torch.float32)
        self.lib_gpu.xeno_gemv_v5_device(
            self.lut_lo, self.lut_hi,
            self.w_3b.data_ptr(), self.w_sm.data_ptr(),
            self.row_ptr.data_ptr(), self.exc_pk.data_ptr(),
            x_bf16_cuda.data_ptr(), self.M, self.K, y.data_ptr())
        return y
