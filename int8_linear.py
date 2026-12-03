"""Int8 weight-only linear for batch-1/4 decoding (Triton). y = x @ (q * scale)^T, scale per output row.

Decode-time matmuls are memory-bandwidth bound (bf16 12288x2048 GEMV ~127 us at ~400 GB/s on the RTX 5060 Ti),
so halving weight bytes cuts both VRAM and time. Accuracy is checked against bf16 in `__main__`.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _int8_gemv(x_ptr, w_ptr, s_ptr, y_ptr, M, N, K,
               stride_xm, stride_wn, stride_ym,
               BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, M_MAX: tl.constexpr):
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = rn < N
    scale = tl.load(s_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)
    for m in tl.static_range(M_MAX):
        if m < M:
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                rk = k0 + tl.arange(0, BLOCK_K)
                k_mask = rk < K
                x = tl.load(x_ptr + m * stride_xm + rk, mask=k_mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + rn[:, None] * stride_wn + rk[None, :],
                            mask=n_mask[:, None] & k_mask[None, :], other=0).to(tl.float32)
                acc += tl.sum(w * x[None, :], axis=1)
            tl.store(y_ptr + m * stride_ym + rn, (acc * scale).to(y_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def _int8_gemm(x_ptr, w_ptr, s_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_ym,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Prefill-sized batches (M > 8): tiled x @ (q * s)^T with int8 weights dequantized per tile in registers."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :],
                    mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        w = tl.load(w_ptr + rn[None, :] * stride_wn + rk[:, None],
                    mask=(rn[None, :] < N) & (rk[:, None] < K), other=0)
        acc += tl.dot(x, w.to(x.dtype))
    scale = tl.load(s_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)
    out = (acc * scale[None, :]).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + rm[:, None] * stride_ym + rn[None, :], out, mask=(rm[:, None] < M) & (rn[None, :] < N))


def quantize(weight):
    """bf16/fp16 [N, K] -> (int8 [N, K], fp32 scale [N]). Symmetric per-output-row."""
    w = weight.float()
    scale = w.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    q = torch.clamp(torch.round(w / scale[:, None]), -127, 127).to(torch.int8).contiguous()
    return q, scale.contiguous()


# Best (BLOCK_N, BLOCK_K) per (N, K) from the cache-honest 28-layer CUDA-graph sweep on the RTX 5060 Ti (2026-12-02).
TUNED = {(4096, 2048): (64, 128), (12288, 2048): (16, 128), (2048, 2048): (16, 256), (2048, 6144): (16, 512)}


def int8_linear(x, q, scale, block_n=None, block_k=None):
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M, K = x2.shape
    N = q.shape[0]
    if block_n is None:
        block_n, block_k = TUNED.get((N, K), (16, 256))
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    if M > 8:
        # Prefill-sized batches (voice prefix / inline prompt rows): tiled tensor-core GEMM. The former
        # dequantize-whole-weight fallback added ~30 ms to Maya's first audio (evidence/maya-int8-scenes-20261202).
        bm = 16 if M <= 16 else 32 if M <= 32 else 64
        grid = (triton.cdiv(M, bm), triton.cdiv(N, 64))
        _int8_gemm[grid](x2, q, scale, y, M, N, K, x2.stride(0), q.stride(0), y.stride(0),
                         BLOCK_M=bm, BLOCK_N=64, BLOCK_K=64)
        return y.reshape(*shape[:-1], N)
    grid = (triton.cdiv(N, block_n),)
    _int8_gemv[grid](x2, q, scale, y, M, N, K, x2.stride(0), q.stride(0), y.stride(0),
                     BLOCK_N=block_n, BLOCK_K=block_k, M_MAX=8)
    return y.reshape(*shape[:-1], N)


class Int8Linear(torch.nn.Module):
    """Bias-free nn.Linear replacement holding int8 rows + fp32 per-row scales (may be views of a fused tensor)."""

    def __init__(self, q, scale):
        super().__init__()
        self.register_buffer("q", q, persistent=False)
        self.register_buffer("scale", scale, persistent=False)
        self.out_features, self.in_features = q.shape

    @classmethod
    def from_linear(cls, linear):
        if linear.bias is not None:
            raise ValueError("Int8Linear supports bias-free projections only")
        return cls(*quantize(linear.weight.data))

    def forward(self, x):
        return int8_linear(x, self.q, self.scale)


if __name__ == "__main__":
    import time

    def bench(fn, n=300):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / n * 1e6

    torch.manual_seed(0)
    shapes = {"qkv": (4096, 2048), "gate_up": (12288, 2048), "o_proj": (2048, 2048), "down": (2048, 6144)}
    for M in (1, 4):
        for name, (N, K) in shapes.items():
            w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            q, s = quantize(w)
            ref = torch.nn.functional.linear(x, w).float()
            best = None
            for bn in (16, 32, 64):
                for bk in (128, 256, 512):
                    t = bench(lambda: int8_linear(x, q, s, bn, bk), 100)
                    if best is None or t < best[0]:
                        best = (t, bn, bk)
            out = int8_linear(x, q, s, best[1], best[2]).float()
            err = ((out - ref).norm() / ref.norm()).item()
            tb = bench(lambda: torch.nn.functional.linear(x, w))
            print(f"M={M} {name:8s} bf16 {tb:6.1f} us | int8 {best[0]:6.1f} us (BN={best[1]},BK={best[2]}) "
                  f"speedup {tb / best[0]:.2f}x | rel.err {err:.4f}")
