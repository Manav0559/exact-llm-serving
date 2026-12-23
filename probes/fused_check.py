"""Are the fused kernels (twoclocks/fused.py) bit-identical to the eager ops, and how much time do they save?

1. rsqrt: libdevice rsqrtf (Triton) vs torch.rsqrt on EVERY positive float32 bit pattern (+inf, nan).
2. silu_mul: every finite fp16 g x 1024 fp16 u values (incl. specials) vs F.silu(g) * u.
3. rope: 40 batches of q/k-like tensors drawn from all fp16 values and from real-scale values, real cos/sin
   for positions up to 1200, transposed (projection) layout. A stride difference also counts as a diff.
4. rms: 40,000 rows x 1536 of varied scale vs LeanQwen2._rms eager.
5. Model level: FastExecutor fused on/off (both with graphs and cached attention): final-chunk logits,
   every decode's logits (8 prompt lengths x 140 decodes) and every layer's KV; tokens vs the oracle.
6. Timing: 12 ABBA pairs each for 60 decodes after a 768-token prompt and for a 768-token prefill.

  python probes/fused_check.py                   # needs a T4; prints FZ lines (JSON)

Result: evidence/r10_r11_fused_partial.md (explains the rsqrt and rope diffs, see also probes/fused_diag.py).
"""
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks import fused as fk  # noqa: E402
from twoclocks.engine import FastExecutor, Req  # noqa: E402
from twoclocks.lean import _rotate_half  # noqa: E402
from twoclocks.model import chunk_spans, load_target, new_cache, oracle_tokens  # noqa: E402


def out(tag, **kw):
    print("FZ", json.dumps(dict(tag=tag, **kw)), flush=True)


@triton.jit
def _rsqrt_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(o_ptr + i, libdevice.rsqrt(tl.load(x_ptr + i, mask=m)), mask=m)


@torch.inference_mode()
def check_rsqrt():
    step = 1 << 27
    diffs = 0
    total = 0
    for start in range(0, 0x7F800001 + 1, step):
        stop = min(start + step, 0x7F800002)
        bits = torch.arange(start, stop, dtype=torch.int64, device="cuda").to(torch.int32)
        x = bits.view(torch.float32)
        ref = torch.rsqrt(x)
        got = torch.empty_like(x)
        n = x.numel()
        _rsqrt_kernel[((n + 1023) // 1024,)](x, got, n, BLOCK=1024, enable_fp_fusion=False)
        same = (ref.view(torch.int32) == got.view(torch.int32)) | (torch.isnan(ref) & torch.isnan(got))
        diffs += int((~same).sum())
        total += n
    out("rsqrt_all_positive_floats", total=total, diffs=diffs)


@torch.inference_mode()
def check_silu():
    allh = torch.arange(0, 1 << 16, dtype=torch.int32, device="cuda").to(torch.int16).view(torch.float16)
    g_all = allh[torch.isfinite(allh)]
    gen = torch.Generator(device="cuda").manual_seed(1)
    u_vals = torch.cat([torch.tensor([0.0, -0.0, 1.0, -1.0, 65504.0, -65504.0, 6e-8, 1e-4], device="cuda",
                                     dtype=torch.float16),
                        (torch.randn(1016, device="cuda", generator=gen) * 4).half()])
    diffs = 0
    for j in range(0, u_vals.numel(), 64):
        u = u_vals[j:j + 64]
        g = g_all[None, :].expand(u.numel(), -1).contiguous()
        uu = u[:, None].expand_as(g).contiguous()
        ref = F.silu(g) * uu
        got = fk.silu_mul(g, uu)
        same = (ref.view(torch.int16) == got.view(torch.int16)) | (torch.isnan(ref) & torch.isnan(got))
        diffs += int((~same).sum())
    out("silu_mul", g_values=g_all.numel(), u_values=u_vals.numel(), diffs=diffs)


def rope_cos_sin(pos, hd=128, theta=1000000.0):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.int64, device="cuda").float() / hd))
    freqs = (inv[None, :, None].float() @ pos[None, None, :].float()).transpose(1, 2)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().half().unsqueeze(1), emb.sin().half().unsqueeze(1)


@torch.inference_mode()
def check_rope():
    gen = torch.Generator(device="cuda").manual_seed(2)
    allh = torch.arange(0, 1 << 16, dtype=torch.int32, device="cuda").to(torch.int16).view(torch.float16)
    finite = allh[torch.isfinite(allh)]
    diffs = 0
    elems = 0
    for b in range(40):
        H = 12 if b % 2 == 0 else 2
        L = 128 if b % 3 else 1
        p0 = (b * 97) % 1100
        pos = torch.arange(p0, p0 + L, device="cuda")
        cos, sin = rope_cos_sin(pos)
        if b % 4 == 0:
            idx = torch.randint(0, finite.numel(), (L * H * 128,), device="cuda", generator=gen)
            lin = finite[idx].view(1, L, H * 128)
        else:
            lin = (torch.randn(1, L, H * 128, device="cuda", generator=gen) * (0.1 * (b % 7 + 1)) * 10).half()
        x = lin.view(1, L, H, 128).transpose(1, 2)                  # projection layout, as in the model
        ref = (x * cos) + (_rotate_half(x) * sin)
        got = fk.rope(x, cos, sin)
        same = (ref.view(torch.int16) == got.view(torch.int16)) | (torch.isnan(ref) & torch.isnan(got))
        diffs += int((~same).sum())
        diffs += int(ref.stride() != got.stride())
        elems += ref.numel()
    out("rope", elements=elems, diffs=diffs)


@torch.inference_mode()
def check_rms(model):
    from twoclocks.lean import LeanQwen2
    lean = LeanQwen2(model)
    gen = torch.Generator(device="cuda").manual_seed(3)
    diffs = 0
    rows = 0
    w = model.model.layers[0].input_layernorm.weight
    for b in range(40):
        scale = [1e-3, 0.05, 1.0, 20.0, 300.0][b % 5]
        x = (torch.randn(1, 1000, 1536, device="cuda", generator=gen) * scale).half()
        if b % 10 == 9:
            x[0, :10, :7] = 0
        ww = w if b % 2 == 0 else model.model.layers[b % 28].post_attention_layernorm.weight
        ref = lean._rms(x, ww, False)
        got = fk.rms(x, ww, lean.eps)
        diffs += int((ref.view(torch.int16) != got.view(torch.int16)).sum())
        rows += 1000
    out("rms", rows=rows, diffs=diffs)


def prefill(ex, model, p, n_out=141):
    r = Req("x", p, n_out, 0)
    r.cache = new_cache(model)
    spans = chunk_spans(len(p))
    tok = None
    for j, (s, e) in enumerate(spans):
        tok = ex.run(r, p[s:e], final=(j == len(spans) - 1))
    return r, tok


@torch.inference_mode()
def model_level(model):
    rng = random.Random(21)
    a = FastExecutor(model, "cuda", fused=False)
    b = FastExecutor(model, "cuda", fused=True)
    res = dict(prompts=0, final_logits_diff=0, decode_rows=0, decode_logits_diff=0, kv_layers_diff=0,
               oracle_token_mismatch=0, fused_active=b.fused)
    for L in (1, 5, 127, 128, 129, 300, 640, 768):
        p = [rng.randrange(150000) for _ in range(L)]
        ra, ta = prefill(a, model, p)
        la = a.last_logits.clone()
        rb, tb = prefill(b, model, p)
        res["final_logits_diff"] += int(not torch.equal(la, b.last_logits))
        toks = [int(ta.item())]
        for _ in range(140):
            ta = a.run(ra, [toks[-1]])
            la = a.last_logits.clone()
            b.run(rb, [toks[-1]])
            res["decode_rows"] += 1
            res["decode_logits_diff"] += int(not torch.equal(la, b.last_logits))
            toks.append(int(ta.item()))
        res["kv_layers_diff"] += sum(int(not (torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values)))
                                     for x, y in zip(ra.cache.layers, rb.cache.layers))
        res["oracle_token_mismatch"] += int(oracle_tokens(model, p, 141) != toks)
        res["prompts"] += 1
    out("model_level", **res)


@torch.inference_mode()
def timing(model):
    gen = torch.Generator().manual_seed(7)
    p = torch.randint(0, 150000, (768,), generator=gen).tolist()
    exs = {False: FastExecutor(model, "cuda", fused=False), True: FastExecutor(model, "cuda", fused=True)}

    def decode(flag):
        r, tok = prefill(exs[flag], model, p, 61)
        tok = int(tok.item())
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(60):
            tok = int(exs[flag].run(r, [tok]).item())
        return (time.perf_counter() - t) * 1e3 / 60

    def pre(flag):
        torch.cuda.synchronize()
        t = time.perf_counter()
        r, tok = prefill(exs[flag], model, p, 1)
        int(tok.item())
        return (time.perf_counter() - t) * 1e3

    for name, fn in (("decode_ms", decode), ("prefill768_ms", pre)):
        fn(False), fn(True)
        pairs = []
        for i in range(12):
            order = (False, True, True, False) if i % 2 == 0 else (True, False, False, True)
            ms = {False: [], True: []}
            for f in order:
                ms[f].append(fn(f))
            pairs.append((statistics.mean(ms[False]), statistics.mean(ms[True])))
        ratios = sorted(y / x for x, y in pairs)
        out("timing", what=name, pairs=len(pairs), unfused=round(statistics.median(x for x, _ in pairs), 2),
            fused=round(statistics.median(y for _, y in pairs), 2), ratio_median=round(statistics.median(ratios), 4),
            ratio_min=round(ratios[0], 4), ratio_max=round(ratios[-1], 4), fused_faster_in=sum(r < 1 for r in ratios))


def main():
    out("versions", torch=torch.__version__, triton=triton.__version__)
    check_rsqrt()
    check_silu()
    check_rope()
    model = load_target()
    check_rms(model)
    model_level(model)
    timing(model)


if __name__ == "__main__":
    main()
