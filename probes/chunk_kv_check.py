"""Would caching the expanded K/V of prefill chunks (twoclocks/lean.py: cached_chunk_kv) save time, exactly?

1. Model level: FastExecutor with chunk_kv on/off, prompts of 129..900 tokens (2..8 chunks, full and
   partial final chunks): final-chunk logits and every layer's KV cache must be bit-identical; first 20
   tokens must equal the Transformers oracle.
2. Timing: 12 interleaved ABBA pairs of a 768-token prefill (6 chunks), ms per prefill.

  python probes/chunk_kv_check.py                # needs a T4; prints CK lines (JSON)

Result: evidence/r9_chunk_kv.md (exact, no measurable gain, so it is off by default).
"""
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.engine import FastExecutor, Req  # noqa: E402
from twoclocks.model import chunk_spans, load_target, new_cache, oracle_tokens  # noqa: E402


def out(tag, **kw):
    print("CK", json.dumps(dict(tag=tag, **kw)), flush=True)


def prefill(ex, model, p):
    r = Req("x", p, 21, 0)
    r.cache = new_cache(model)
    spans = chunk_spans(len(p))
    tok = None
    for j, (s, e) in enumerate(spans):
        tok = ex.run(r, p[s:e], final=(j == len(spans) - 1))
    return r, tok


@torch.inference_mode()
def model_level(model):
    rng = random.Random(11)
    a = FastExecutor(model, "cuda", chunk_kv=False)
    b = FastExecutor(model, "cuda", chunk_kv=True)
    res = dict(prompts=0, logits_diff=0, kv_layers_diff=0, oracle_token_mismatch=0)
    for L in (129, 200, 256, 300, 384, 500, 512, 640, 700, 768, 769, 900):
        p = [rng.randrange(150000) for _ in range(L)]
        ra, ta = prefill(a, model, p)
        la = a.last_logits.clone()
        rb, tb = prefill(b, model, p)
        res["logits_diff"] += int(not torch.equal(la, b.last_logits))
        res["kv_layers_diff"] += sum(int(not (torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values)))
                                     for x, y in zip(ra.cache.layers, rb.cache.layers))
        toks = [int(tb.item())]
        for _ in range(19):
            toks.append(int(b.run(rb, [toks[-1]]).item()))
        res["oracle_token_mismatch"] += int(oracle_tokens(model, p, 20) != toks)
        res["prompts"] += 1
    out("model_level", **res)


@torch.inference_mode()
def timing(model):
    gen = torch.Generator().manual_seed(8)
    p = torch.randint(0, 150000, (768,), generator=gen).tolist()
    exs = {False: FastExecutor(model, "cuda", chunk_kv=False), True: FastExecutor(model, "cuda", chunk_kv=True)}

    def run(flag):
        torch.cuda.synchronize()
        t = time.perf_counter()
        r, tok = prefill(exs[flag], model, p)
        int(tok.item())
        return (time.perf_counter() - t) * 1e3

    for f in (False, True, False, True):
        run(f)
    pairs = []
    for i in range(12):
        order = (False, True, True, False) if i % 2 == 0 else (True, False, False, True)
        ms = {False: [], True: []}
        for f in order:
            ms[f].append(run(f))
        pairs.append((statistics.mean(ms[False]), statistics.mean(ms[True])))
    ratios = sorted(y / x for x, y in pairs)
    out("timing_prefill768", pairs=len(pairs), stock_ms=round(statistics.median(x for x, _ in pairs), 2),
        cached_ms=round(statistics.median(y for _, y in pairs), 2), ratio_median=round(statistics.median(ratios), 4),
        ratio_min=round(ratios[0], 4), ratio_max=round(ratios[-1], 4), cached_faster_in=sum(r < 1 for r in ratios))


def main():
    model = load_target()
    model_level(model)
    timing(model)
    from types import SimpleNamespace
    from twoclocks.variants import make_variant
    e = make_variant(SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8), "optimized")
    out("engine", selftest=e.counters.get("fast_selftest"), executor=e.counters.get("executor"),
        dec_attn=getattr(e.exec, "dec_attn", None), chunk_kv=getattr(e.exec, "chunk_kv", None),
        calib_decode_ms=e.counters.get("calib_decode_ms"), calib_chunk_ms=e.counters.get("calib_chunk_ms"))


if __name__ == "__main__":
    main()
