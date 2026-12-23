"""Batched GEMV kernels that reproduce cuBLAS's M=1 fp32 summation order for every row
(orders from evidence/r26_fprev_stage1.md and r27; CPU reference: twoclocks/batched_gemv.py).

M=1 means one input row, which is what a single-request decode gives every Linear. cuBLAS spreads each dot
product over several threads ("lanes"), each with its own partial sum, and then combines the lanes. Copying
the lane layout and the way the lanes are combined is what makes the result bit-identical.

Each program owns BLOCK_N output columns and ALL B input rows, so every weight element is read once per
batch instead of once per request. The accumulation mirrors cuBLAS exactly:

  gemvx:L (k/v/down_proj L=32, lm_head L=8): lane l sums x[l]w[l], x[l+L]w[l+L], ... sequentially; then the
         shuffle-down tree lane l += lane l+16, +8, +4, +2, +1 (done with reshape / split / add, not tl.sum).
  gemv2T (q/o/gate/up_proj):   16 lanes, K in segments of 512; per segment lane l sums s*512+l, +16, ...
         from a fresh accumulator; per lane (seg0 + seg1) + seg2 ...; then the 16 lane sums are added strictly
         in lane order.
  bias:  y = fp16(fp32(root) + fp32(bias))  ("post32", measured on the T4 for both families).

fp16 x fp16 products are exact in fp32 and FMA contraction is disabled, so each add is one fp32 rounding in
the same order as cuBLAS. Known edge: an accumulator starting at +0 turns a root of -0 into +0 (cuBLAS may
keep -0); only an all-zero dot product can hit it.

Which family a Linear uses is a fixed table (QWEN_DECODE_FAMILY), measured on the T4. The orders hold for the
tested cuBLAS build (12.6.4.1), GPU and shapes only (evidence/r26_fprev_stage1.md), so a Linear may be added
only after probes/batched_gemv_check.py shows it bit-exact against F.linear. At run time the guard is the
warmup self-test: if a batched row differs, the "/nobatch" fallback tier is used.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False


# Kernel parameters: BB = rows computed (always 8; rows >= B are masked out), BN = output columns per program,
# J = chain steps loaded at once, sxb / swn / syb = row strides of x, w and y.
# _halve is one level of the shuffle-down tree, _accum adds J chain steps to every lane, and _gemvx_kernel and
# _gemv2t_kernel are the two families described above.
if HAVE_TRITON:
    @triton.jit
    def _halve(v, BB: tl.constexpr, BN: tl.constexpr, H: tl.constexpr):
        # v: [BB, BN, 2H] -> v[..., l] + v[..., l + H]  for l < H
        v = tl.reshape(v, [BB, BN, 2, H])
        v = tl.permute(v, (0, 1, 3, 2))
        lo, hi = tl.split(v)
        return lo + hi

    @triton.jit
    def _accum(acc, prod, BB: tl.constexpr, BN: tl.constexpr, L: tl.constexpr, J: tl.constexpr):
        # prod: [BB, BN, J*L], element jj*L + l is chain step jj of lane l; add steps jj = 0..J-1 in order
        if J == 1:
            acc = acc + tl.reshape(prod, [BB, BN, L])
        elif J == 2:
            p = tl.permute(tl.reshape(prod, [BB, BN, 2, L]), (0, 1, 3, 2))
            p0, p1 = tl.split(p)
            acc = acc + p0
            acc = acc + p1
        else:                                            # J == 4, jj = 2a + b
            p = tl.permute(tl.reshape(prod, [BB, BN, 2, 2, L]), (0, 1, 4, 2, 3))
            qb0, qb1 = tl.split(p)                       # b = 0 / 1, each [BB, BN, L, 2(a)]
            j0, j2 = tl.split(qb0)
            j1, j3 = tl.split(qb1)
            acc = acc + j0
            acc = acc + j1
            acc = acc + j2
            acc = acc + j3
        return acc

    @triton.jit
    def _gemvx_kernel(x_ptr, w_ptr, b_ptr, y_ptr, B, N, K, sxb, swn, syb,
                      HAS_BIAS: tl.constexpr, BB: tl.constexpr, BN: tl.constexpr, CHAIN: tl.constexpr,
                      LANES: tl.constexpr, J: tl.constexpr):
        pid = tl.program_id(0)
        offs_n = pid * BN + tl.arange(0, BN)
        offs_b = tl.arange(0, BB)
        kk = tl.arange(0, J * LANES)
        mn = offs_n < N
        mb = offs_b < B
        acc = tl.zeros([BB, BN, LANES], dtype=tl.float32)
        for j in range(CHAIN // J):                      # J consecutive chain steps per load, added in order
            k = j * J * LANES + kk
            w = tl.load(w_ptr + offs_n[:, None] * swn + k[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
            x = tl.load(x_ptr + offs_b[:, None] * sxb + k[None, :], mask=mb[:, None], other=0.0).to(tl.float32)
            acc = _accum(acc, x[:, None, :] * w[None, :, :], BB, BN, LANES, J)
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
                       SEG: tl.constexpr, J: tl.constexpr):
        pid = tl.program_id(0)
        offs_n = pid * BN + tl.arange(0, BN)
        offs_b = tl.arange(0, BB)
        lane = tl.arange(0, 16)
        kk = tl.arange(0, J * 16)
        mn = offs_n < N
        mb = offs_b < B
        tot = tl.zeros([BB, BN, 16], dtype=tl.float32)
        for s in tl.static_range(NSEG):
            acc = tl.zeros([BB, BN, 16], dtype=tl.float32)
            for j in range(SEG // (16 * J)):
                k = s * SEG + j * J * 16 + kk
                w = tl.load(w_ptr + offs_n[:, None] * swn + k[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
                x = tl.load(x_ptr + offs_b[:, None] * sxb + k[None, :], mask=mb[:, None], other=0.0).to(tl.float32)
                acc = _accum(acc, x[:, None, :] * w[None, :, :], BB, BN, 16, J)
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


import os

# Launch configuration (does not change the summation order): output tile, warps, chain steps per load.
# Default for calls that pass none; the engine passes TUNED below. The TC_BG_* variables are read at import.
CFG = dict(block_n=int(os.environ.get("TC_BG_BN", 16)), num_warps=int(os.environ.get("TC_BG_WARPS", 4)),
           unroll=int(os.environ.get("TC_BG_UNROLL", 1)))


# Fastest exact launch config per Linear on the T4 (sweep: evidence r30, r31; every config tried was exact):
# (block_n, num_warps, unroll). v_proj shares k_proj's shape, up_proj shares gate_proj's.
TUNED = {"q_proj": (8, 4, 4), "k_proj": (4, 8, 4), "v_proj": (4, 8, 4), "o_proj": (8, 2, 4),
         "gate_proj": (8, 2, 4), "up_proj": (8, 2, 4), "down_proj": (16, 4, 4), "lm_head": (16, 2, 4)}


def batched_linear(X: torch.Tensor, W: torch.Tensor, bias: torch.Tensor | None, family: str,
                   block_n: int | None = None, lanes: int = 32, num_warps: int | None = None,
                   unroll: int | None = None) -> torch.Tensor:
    """X: [B, K] fp16 (B <= 8), W: [N, K] fp16 contiguous, bias: [N] fp16 or None. Returns [B, N] fp16 equal,
    row by row, to cuBLAS's M=1 F.linear for the given kernel family ("gemvx" with `lanes` 32 or 8, or
    "gemv2t"). block_n, num_warps and unroll only affect speed (None = CFG)."""
    block_n = block_n or CFG["block_n"]
    num_warps = num_warps or CFG["num_warps"]
    J = unroll or CFG["unroll"]
    B, K = X.shape
    N = W.shape[0]
    assert W.is_contiguous() and X.stride(1) == 1 and B <= 8 and J in (1, 2, 4)
    y = torch.empty((B, N), dtype=torch.float16, device=X.device)
    grid = (triton.cdiv(N, block_n),)
    b = bias if bias is not None else W  # dummy pointer when no bias
    if family == "gemvx":
        assert K % (lanes * J) == 0 and lanes in (8, 16, 32)
        _gemvx_kernel[grid](X, W, b, y, B, N, K, X.stride(0), W.stride(0), y.stride(0), HAS_BIAS=bias is not None,
                            BB=8, BN=block_n, CHAIN=K // lanes, LANES=lanes, J=J, num_warps=num_warps,
                            enable_fp_fusion=False)
    elif family == "gemv2t":
        assert K % 512 == 0
        _gemv2t_kernel[grid](X, W, b, y, B, N, K, X.stride(0), W.stride(0), y.stride(0), HAS_BIAS=bias is not None,
                             BB=8, BN=block_n, NSEG=K // 512, SEG=512, J=J, num_warps=num_warps,
                             enable_fp_fusion=False)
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
