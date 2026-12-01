"""T4 probe: cached decode attention (twoclocks/lean.py: cached_decode_attention) vs the stock call.

1. Op level: for S = 1 .. 1100 (incremental appends, rebuilds at random points, growth boundaries),
   compare against F.scaled_dot_product_attention(q, k, v, enable_gqa=True) with PyTorch's default
   backend choice (what the oracle calls), bit for bit. Also reports which backend the stock call used.
2. Model level: FastExecutor with and without cached attention, teacher-forced on the stock path's
   tokens, for several prompt lengths and 140 decodes each: every decode's full logits row must be
   identical; tokens must equal the Transformers oracle.
3. Timing: interleaved ABBA pairs (>= 10) of 60 decodes after a 768-token prompt, per-decode ms.

  python probes/dec_attn_check.py          # prints DA lines (JSON)
"""
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.engine import FastExecutor, Req  # noqa: E402
from twoclocks.lean import cached_decode_attention, math_sdpa_available  # noqa: E402
from twoclocks.model import chunk_spans, load_target, new_cache, oracle_tokens  # noqa: E402


def out(tag, **kw):
    print("DA", json.dumps(dict(tag=tag, **kw)), flush=True)


class Lay:
    pass


@torch.inference_mode()
def op_level():
    g = torch.Generator(device="cuda").manual_seed(3)
    rng = random.Random(4)
    diffs = rows = 0
    first_bad = None
    for trial in range(3):
        lay = Lay()
        S0 = rng.choice([1, 5, 128, 300])
        k = torch.randn(1, 2, S0, 128, device="cuda", dtype=torch.float16, generator=g)
        v = torch.randn(1, 2, S0, 128, device="cuda", dtype=torch.float16, generator=g)
        for step in range(1100 - S0):
            k = torch.cat([k, torch.randn(1, 2, 1, 128, device="cuda", dtype=torch.float16, generator=g)], dim=-2)
            v = torch.cat([v, torch.randn(1, 2, 1, 128, device="cuda", dtype=torch.float16, generator=g)], dim=-2)
            q = torch.randn(1, 12, 1, 128, device="cuda", dtype=torch.float16, generator=g)
            if rng.random() < 0.01:
                lay = Lay()
            ref = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, scale=128 ** -0.5,
                                                 is_causal=False, enable_gqa=True)
            got = cached_decode_attention(lay, q, k, v, 128 ** -0.5, 6)
            rows += 1
            if not torch.equal(ref, got):
                diffs += 1
                first_bad = first_bad or (trial, k.shape[-2])
    out("op_level", rows=rows, diffs=diffs, first_bad=first_bad, math_sdpa_available=math_sdpa_available())


@torch.inference_mode()
def model_level(model):
    rng = random.Random(9)
    vocab = 150000
    a = FastExecutor(model, "cuda", dec_attn=False)
    b = FastExecutor(model, "cuda", dec_attn=True)
    res = dict(prompts=0, decode_rows=0, logits_diff=0, oracle_token_mismatch=0)
    for L in (1, 5, 127, 128, 129, 300, 640, 768):
        p = [rng.randrange(vocab) for _ in range(L)]
        ra, rb = Req("a", p, 141, 0), Req("b", p, 141, 0)
        ra.cache, rb.cache = new_cache(model), new_cache(model)
        spans = chunk_spans(L)
        for j, (s, e) in enumerate(spans):
            fin = j == len(spans) - 1
            ta = a.run(ra, p[s:e], final=fin)
            b.run(rb, p[s:e], final=fin)
        toks = [int(ta.item())]
        for i in range(140):
            ta = a.run(ra, [toks[-1]])
            la = a.last_logits.clone()
            b.run(rb, [toks[-1]])
            lb = b.last_logits
            res["decode_rows"] += 1
            res["logits_diff"] += int(not torch.equal(la, lb))
            toks.append(int(ta.item()))
        res["prompts"] += 1
        res["oracle_token_mismatch"] += int(oracle_tokens(model, p, 141) != toks)
    out("model_level", **res)


@torch.inference_mode()
def timing(model):
    gen = torch.Generator().manual_seed(7)
    p = torch.randint(0, 150000, (768,), generator=gen).tolist()
    exs = {False: FastExecutor(model, "cuda", dec_attn=False), True: FastExecutor(model, "cuda", dec_attn=True)}

    def run(flag):
        ex = exs[flag]
        r = Req("t", p, 61, 0)
        r.cache = new_cache(model)
        spans = chunk_spans(len(p))
        for j, (s, e) in enumerate(spans):
            tok = ex.run(r, p[s:e], final=(j == len(spans) - 1))
        tok = int(tok.item())
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(60):
            tok = int(ex.run(r, [tok]).item())
        return (time.perf_counter() - t) * 1e3 / 60

    run(False), run(True)
    pairs = []
    for i in range(12):
        order = (False, True, True, False) if i % 2 == 0 else (True, False, False, True)
        ms = {False: [], True: []}
        for f in order:
            ms[f].append(run(f))
        pairs.append((statistics.mean(ms[False]), statistics.mean(ms[True])))
    ratios = sorted(b / a for a, b in pairs)
    out("timing", pairs=len(pairs), stock_ms=round(statistics.median(a for a, _ in pairs), 2),
        cached_ms=round(statistics.median(b for _, b in pairs), 2),
        ratio_median=round(statistics.median(ratios), 4), ratio_min=round(ratios[0], 4), ratio_max=round(ratios[-1], 4),
        cached_faster_in=sum(r < 1 for r in ratios))


def main():
    model = load_target()
    op_level()
    model_level(model)
    timing(model)
    from types import SimpleNamespace
    from twoclocks.variants import make_variant
    e = make_variant(SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8), "optimized")
    out("engine", selftest=e.counters.get("fast_selftest"), executor=e.counters.get("executor"),
        dec_attn=getattr(e.exec, "dec_attn", None), calib_decode_ms=e.counters.get("calib_decode_ms"))


if __name__ == "__main__":
    main()
