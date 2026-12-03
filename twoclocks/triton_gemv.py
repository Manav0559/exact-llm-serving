"""Batched GEMV kernels that reproduce cuBLAS's M=1 fp32 summation order for every row (Stage 2 of the exact
batched-decode study; orders from evidence/r26_fprev_stage1.md, CPU reference twoclocks/batched_gemv.py).

Each program owns BLOCK_N output columns and ALL B input rows, so every weight element is read once per
batch instead of once per request. The accumulation mirrors cuBLAS exactly:

  gemvx:L (k/v/down_proj L=32, lm_head L=8): lane l sums x[l]w[l], x[l+L]w[l+L], ... sequentially; then the
         shuffle-down tree lane l += lane l+16, +8, +4, +2, +1 (done with reshape / split / add, not tl.sum).
  gemv2T (q_proj on the T4):   16 lanes, K in segments of 512; per segment lane l sums s*512+l, +16, ...
         from a fresh accumulator; per lane (seg0 + seg1) + seg2 ...; then the 16 lane sums are added strictly
         in lane order.
  bias:  y = fp16(fp32(root) + fp32(bias))  ("post32", measured on the T4 for both families).

fp16 x fp16 products are exact in fp32 and FMA contraction is disabled, so each add is one fp32 rounding in
the same order as cuBLAS. Known edge: an accumulator starting at +0 turns a root of -0 into +0 (cuBLAS may
keep -0); only an all-zero dot product can hit it.

Which family a given Linear uses is decided per shape by the T4 profiler guard (evidence r25/r26); the
engine must only use these kernels for shapes verified bit-exact against F.linear on the T4
(probes/batched_gemv_check.py), with its own self-test fallback.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False


if HAVE_TRITON:
    @triton.jit
    def _halve(v, BB: tl.constexpr, BN: tl.constexpr, H: tl.constexpr):
        # v: [BB, BN, 2H] -> v[..., l] + v[..., l + H]  for l < H
        v = tl.reshape(v, [BB, BN, 2, H])
        v = tl.permute(v, (0, 1, 3, 2))
        lo, hi = tl.split(v)
        return lo + hi

    @triton.jit
    def _gemvx_kernel(x_ptr, w_ptr, b_ptr, y_ptr, B, N, K, sxb, swn, syb,
                      HAS_BIAS: tl.constexpr, BB: tl.constexpr, BN: tl.constexpr, CHAIN: tl.constexpr,
                      LANES: tl.constexpr):
        pid = tl.program_id(0)
        offs_n = pid * BN + tl.arange(0, BN)
        offs_b = tl.arange(0, BB)
        lane = tl.arange(0, LANES)
        mn = offs_n < N
        mb = offs_b < B
        acc = tl.zeros([BB, BN, LANES], dtype=tl.float32)
        for j in range(CHAIN):
            k = j * LANES + lane
            w = tl.load(w_ptr + offs_n[:, None] * swn + k[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
            x = tl.load(x_ptr + offs_b[:, None] * sxb + k[None, :], mask=mb[:, None], other=0.0).to(tl.float32)
            acc = acc + x[:, None, :] * w[None, :, :]
        v = acc
        if LANES >= 32:
            v = _halve(v, BB, BN, 16)
        if LANES >= 16:
            v = _halve(v, BB, BN, 8)
        v = _halve(v, BB, BN, 4)
        v = _halve(v, BB, BN, 2)
        v = _halve(v, BB, BN, 1)
        y = tl.reshape(v, [BB, BN])
        if HAS_BIAS:
            y = y + tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)[None, :]
        tl.store(y_ptr + offs_b[:, None] * syb + offs_n[None, :], y.to(tl.float16), mask=mb[:, None] & mn[None, :])

    @triton.jit
    def _gemv2t_kernel(x_ptr, w_ptr, b_ptr, y_ptr, B, N, K, sxb, swn, syb,
                       HAS_BIAS: tl.constexpr, BB: tl.constexpr, BN: tl.constexpr, NSEG: tl.constexpr,
                       SEG: tl.constexpr):
        pid = tl.program_id(0)
        offs_n = pid * BN + tl.arange(0, BN)
        offs_b = tl.arange(0, BB)
        lane = tl.arange(0, 16)
        mn = offs_n < N
        mb = offs_b < B
        tot = tl.zeros([BB, BN, 16], dtype=tl.float32)
        for s in tl.static_range(NSEG):
            acc = tl.zeros([BB, BN, 16], dtype=tl.float32)
            for j in range(SEG // 16):
                k = s * SEG + j * 16 + lane
                w = tl.load(w_ptr + offs_n[:, None] * swn + k[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
                x = tl.load(x_ptr + offs_b[:, None] * sxb + k[None, :], mask=mb[:, None], other=0.0).to(tl.float32)
                acc = acc + x[:, None, :] * w[None, :, :]
            tot = tot + acc                                  # (0 + seg0) + seg1 + ... == (seg0 + seg1) + ...
        res = tl.zeros([BB, BN], dtype=tl.float32)
        for l in tl.static_range(16):                       # strictly sequential lane sum
            res = res + tl.sum(tl.where(lane[None, None, :] == l, tot, 0.0), axis=2)
        if HAS_BIAS:
            res = res + tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)[None, :]
        tl.store(y_ptr + offs_b[:, None] * syb + offs_n[None, :], res.to(tl.float16), mask=mb[:, None] & mn[None, :])


def available(device) -> bool:
    return HAVE_TRITON and str(device).startswith("cuda")


# Kernel family per decode Linear, measured on the T4 (evidence/r26, r27): (family, lanes)
QWEN_DECODE_FAMILY = {"q_proj": ("gemv2t", 16), "k_proj": ("gemvx", 32), "v_proj": ("gemvx", 32),
                      "o_proj": ("gemv2t", 16), "gate_proj": ("gemv2t", 16), "up_proj": ("gemv2t", 16),
                      "down_proj": ("gemvx", 32), "lm_head": ("gemvx", 8)}


def batched_linear(X: torch.Tensor, W: torch.Tensor, bias: torch.Tensor | None, family: str,
                   block_n: int = 16, lanes: int = 32) -> torch.Tensor:
    """X: [B, K] fp16 (B <= 8), W: [N, K] fp16 contiguous, bias: [N] fp16 or None. Returns [B, N] fp16 equal,
    row by row, to cuBLAS's M=1 F.linear for the given kernel family ("gemvx" with `lanes` 32 or 8, or
    "gemv2t")."""
    B, K = X.shape
    N = W.shape[0]
    assert W.is_contiguous() and X.stride(1) == 1 and B <= 8
    y = torch.empty((B, N), dtype=torch.float16, device=X.device)
    grid = (triton.cdiv(N, block_n),)
    b = bias if bias is not None else W  # dummy pointer when no bias
    if family == "gemvx":
        assert K % lanes == 0 and lanes in (8, 16, 32)
        _gemvx_kernel[grid](X, W, b, y, B, N, K, X.stride(0), W.stride(0), y.stride(0), HAS_BIAS=bias is not None,
                            BB=8, BN=block_n, CHAIN=K // lanes, LANES=lanes, enable_fp_fusion=False)
    elif family == "gemv2t":
        assert K % 512 == 0
        _gemv2t_kernel[grid](X, W, b, y, B, N, K, X.stride(0), W.stride(0), y.stride(0), HAS_BIAS=bias is not None,
                             BB=8, BN=block_n, NSEG=K // 512, SEG=512, enable_fp_fusion=False)
    else:
        raise ValueError(family)
    return y


def emulate(X: torch.Tensor, W: torch.Tensor, bias: torch.Tensor | None, family: str,
            lanes: int = 32) -> torch.Tensor:
    """CPU reference for batched_linear: the same order through twoclocks.batched_gemv.replay."""
    from .batched_gemv import gemv2t_merges, gemvx_merges, replay
    K = W.shape[1]
    merges = gemvx_merges(K, lanes) if family == "gemvx" else gemv2t_merges(K)
    return replay(merges, W, X, bias, "post32")
