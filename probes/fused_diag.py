"""What are the rsqrt and RoPE differences that probes/fused_check.py counts?

Reports the bit range of the rsqrt inputs that differ, then replays the same RoPE batches and prints the fp16
bit patterns of every value that differs (at most 30).

  python probes/fused_diag.py                    # needs a T4; prints FD lines (JSON)

Result: evidence/r10_r11_fused_partial.md, section "Diagnostic tc-r12-fdiag" (rsqrt: subnormal inputs only,
which RMSNorm never produces; RoPE: no value differs, only strides).
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fused_check import _rsqrt_kernel, rope_cos_sin  # noqa: E402
from twoclocks import fused as fk  # noqa: E402
from twoclocks.lean import _rotate_half  # noqa: E402


def out(tag, **kw):
    print("FD", json.dumps(dict(tag=tag, **kw)), flush=True)


def hx(t):
    return hex(int(t.view(torch.int16).item()) & 0xFFFF)


@torch.inference_mode()
def main():
    # rsqrt: which inputs differ?
    bits = torch.arange(0, 1 << 24, dtype=torch.int64, device="cuda").to(torch.int32)
    x = bits.view(torch.float32)
    ref = torch.rsqrt(x)
    got = torch.empty_like(x)
    _rsqrt_kernel[((x.numel() + 1023) // 1024,)](x, got, x.numel(), BLOCK=1024, enable_fp_fusion=False)
    bad = (ref.view(torch.int32) != got.view(torch.int32)) & ~(torch.isnan(ref) & torch.isnan(got))
    idx = bad.nonzero().flatten()
    out("rsqrt_low_range", diffs=int(bad.sum()), min_bits=hex(int(idx.min())) if idx.numel() else None,
        max_bits=hex(int(idx.max())) if idx.numel() else None, smallest_normal_bits=hex(0x00800000))
    # rope: the same batches as fused_check.check_rope (same seed)
    gen = torch.Generator(device="cuda").manual_seed(2)
    allh = torch.arange(0, 1 << 16, dtype=torch.int32, device="cuda").to(torch.int16).view(torch.float16)
    finite = allh[torch.isfinite(allh)]
    shown = 0
    for b in range(40):
        H = 12 if b % 2 == 0 else 2
        L = 128 if b % 3 else 1
        p0 = (b * 97) % 1100
        pos = torch.arange(p0, p0 + L, device="cuda")
        cos, sin = rope_cos_sin(pos)
        if b % 4 == 0:
            ix = torch.randint(0, finite.numel(), (L * H * 128,), device="cuda", generator=gen)
            lin = finite[ix].view(1, L, H * 128)
        else:
            lin = (torch.randn(1, L, H * 128, device="cuda", generator=gen) * (0.1 * (b % 7 + 1)) * 10).half()
        xx = lin.view(1, L, H, 128).transpose(1, 2)
        r = (xx * cos) + (_rotate_half(xx) * sin)
        g = fk.rope(xx, cos, sin)
        badm = (r.view(torch.int16) != g.view(torch.int16)) & ~(torch.isnan(r) & torch.isnan(g))
        for (_, h, l, d) in badm.nonzero().tolist():
            if shown >= 30:
                break
            pd = d + 64 if d < 64 else d - 64
            a = xx[0, h, l, d] * cos[0, 0, l, d]
            bb = _rotate_half(xx)[0, h, l, d] * sin[0, 0, l, d]
            out("rope_mismatch", batch=b, real_scale=(b % 4 != 0), x=hx(xx[0, h, l, d]), xp=hx(xx[0, h, l, pd]),
                cos=hx(cos[0, 0, l, d]), sin=hx(sin[0, 0, l, d]), eager_a=hx(a), eager_b=hx(bb), ref=hx(r[0, h, l, d]),
                got=hx(g[0, h, l, d]), ref_f=float(r[0, h, l, d]), got_f=float(g[0, h, l, d]))
            shown += 1


if __name__ == "__main__":
    main()
