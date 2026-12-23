"""Fused elementwise kernels (Triton) that reproduce PyTorch eager fp16 results bit for bit.

"Fused" means several small GPU operations done by one kernel, which saves launches and memory passes.

Each kernel recomputes, per element, exactly the operations the eager reference runs, with every
intermediate rounded where eager rounds it (fp16 outputs of each eager op; fp32 opmath inside an op),
and with FMA contraction disabled so that no multiply-add is fused across a rounding point.
Accurate (not approximate) libdevice exp / IEEE division are used where eager uses expf and '/';
rsqrt uses libdevice rsqrtf, which is what eager's ::rsqrt(float) compiles to. probes/fused_check.py compared
them on the T4 over every positive float: all normal inputs match, and only subnormal inputs (below ~1.2e-38)
differ. RMSNorm never produces those, because it adds eps = 1e-6 first (evidence/r10_r11_fused_partial.md).

What stays in PyTorch: every reduction (the RMSNorm mean), because its summation order is defined by
the eager reduce kernel.

Ops (all single-request, contiguous last dim):
  rms(x, w, eps)       = w * (x.float() * rsqrt(mean(x.float()**2, -1) + eps)).half()
                         -> kernel 1: x.float()**2 (fp32) ; torch.mean ; kernel 2: the rest
  rope(x, cos, sin)    = x*cos + rotate_half(x)*sin, each product and the sum rounded to fp16
  silu_mul(g, u)       = silu(g).half() * u   (silu = g / (1 + exp(-g)) in fp32)

Used only on CUDA with Triton available. If the warmup self-test finds a difference, the "/nofused" fallback
tiers go back to the eager ops.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
    HAVE_TRITON = True
except Exception:              # CPU-only machines: the module imports, kernels are unavailable
    HAVE_TRITON = False

BLOCK = 1024               # elements handled by one kernel program
ALL_OPS = frozenset({"rms", "rope", "act"})
# Verified on the T4: exact (evidence/r10_r11_fused_partial.md), stress score +1.17 Burst / +1.52 Pressure
# (evidence/r14_fused_ab.md).
DEFAULT_OPS = ALL_OPS

# In every kernel: i = flat element indices of this program, m = mask that drops indices past the end.
if HAVE_TRITON:
    @triton.jit
    def _sq_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        x = tl.load(x_ptr + i, mask=m).to(tl.float32)
        tl.store(out_ptr + i, x * x, mask=m)

    @triton.jit
    def _rms_post_kernel(x_ptr, var_ptr, w_ptr, out_ptr, n, D, eps, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        row = i // D
        col = i % D
        x = tl.load(x_ptr + i, mask=m).to(tl.float32)
        var = tl.load(var_ptr + row, mask=m)
        r = libdevice.rsqrt(var + eps)                  # fp32 add, then rsqrtf
        y = (x * r).to(tl.float16)                       # xf * rsqrt(...) ; .to(half)
        w = tl.load(w_ptr + col, mask=m).to(tl.float32)
        tl.store(out_ptr + i, (w * y.to(tl.float32)).to(tl.float16), mask=m)   # w * y (half*half)

    @triton.jit
    def _rope_kernel(x_ptr, cos_ptr, sin_ptr, out_ptr, n, H, L, D, sxh, sxl, soh, sol,
                     BLOCK: tl.constexpr):
        # x, out: [1, H, L, D] with strides (., sxh, sxl, 1); cos, sin: [L, D] contiguous
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        d = i % D
        l = (i // D) % L
        h = i // (D * L)
        half_d = D // 2
        base = h * sxh + l * sxl
        x = tl.load(x_ptr + base + d, mask=m).to(tl.float32)
        partner = tl.where(d < half_d, d + half_d, d - half_d)
        xp = tl.load(x_ptr + base + partner, mask=m).to(tl.float32)
        rot = tl.where(d < half_d, -xp, xp)              # rotate_half: (-x2, x1); negation is exact
        c = tl.load(cos_ptr + l * D + d, mask=m).to(tl.float32)
        s = tl.load(sin_ptr + l * D + d, mask=m).to(tl.float32)
        a = (x * c).to(tl.float16)                       # x * cos      -> fp16
        b = (rot * s).to(tl.float16)                     # rot * sin    -> fp16
        y = (a.to(tl.float32) + b.to(tl.float32)).to(tl.float16)   # a + b -> fp16
        tl.store(out_ptr + h * soh + l * sol + d, y, mask=m)

    @triton.jit
    def _silu_mul_kernel(g_ptr, u_ptr, out_ptr, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        g = tl.load(g_ptr + i, mask=m).to(tl.float32)
        s = libdevice.div_rn(g, 1.0 + libdevice.exp(-g)).to(tl.float16)   # silu in fp32 -> fp16
        u = tl.load(u_ptr + i, mask=m).to(tl.float32)
        tl.store(out_ptr + i, (s.to(tl.float32) * u).to(tl.float16), mask=m)


def available(device) -> bool:
    return HAVE_TRITON and str(device).startswith("cuda")


def _grid(n):
    """Number of programs needed to cover n elements."""
    return ((n + BLOCK - 1) // BLOCK,)


def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """x: [..., D] fp16 contiguous; w: [D] fp16. Matches LeanQwen2._rms (Transformers Qwen2RMSNorm)."""
    D = x.shape[-1]
    n = x.numel()
    sq = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    _sq_kernel[_grid(n)](x, sq, n, BLOCK=BLOCK, enable_fp_fusion=False)
    var = sq.mean(-1, keepdim=True)                       # the eager reduction, unchanged
    out = torch.empty_like(x)
    _rms_post_kernel[_grid(n)](x, var, w, out, n, D, eps, BLOCK=BLOCK, enable_fp_fusion=False)
    return out


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [1, H, L, D] fp16 (any strides with unit last dim); cos, sin: broadcastable [1, 1, L, D] fp16.
    Output has x's memory layout (as the eager x*cos would)."""
    _, H, L, D = x.shape
    assert x.stride(-1) == 1
    out = torch.empty_like(x)
    c = cos.reshape(L, D).contiguous()
    s = sin.reshape(L, D).contiguous()
    n = H * L * D
    _rope_kernel[_grid(n)](x, c, s, out, n, H, L, D, x.stride(1), x.stride(2), out.stride(1), out.stride(2),
                           BLOCK=BLOCK, enable_fp_fusion=False)
    return out


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """g, u: same shape fp16 contiguous. Matches F.silu(g) * u."""
    out = torch.empty_like(g)
    n = g.numel()
    _silu_mul_kernel[_grid(n)](g, u, out, n, BLOCK=BLOCK, enable_fp_fusion=False)
    return out
