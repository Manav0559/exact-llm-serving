"""Is the in-place KV append (twoclocks/lean.py: append_kv) bit-identical to torch.cat, and is it faster?

1. Model level: FastExecutor kv_buf on/off, 8 prompt lengths x 300 decodes (crosses buffer growth):
   every logits row (final chunk + decodes) and every layer's KV bit-identical; tokens equal the oracle.
2. Prefix safety: the engine replays a trace with shared prefixes and repeats, checked against the oracle.
3. Timing: 12 ABBA pairs of 60 decodes after a 768-token prompt, and of a 768-token prefill.

  python probes/kvbuf_check.py                   # needs a T4; prints KB lines (JSON)

Result: evidence/r15_kvbuf.md
"""
import json
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks import driver  # noqa: E402
from twoclocks.engine import FastExecutor, Req  # noqa: E402
from twoclocks.model import chunk_spans, load_target, new_cache, oracle_tokens  # noqa: E402


def out(tag, **kw):
    print("KB", json.dumps(dict(tag=tag, **kw)), flush=True)


def prefill(ex, model, p, n_out):
    r = Req("x", p, n_out, 0)
    r.cache = new_cache(model)
    spans = chunk_spans(len(p))
    tok = None
    for j, (s, e) in enumerate(spans):
        tok = ex.run(r, p[s:e], final=(j == len(spans) - 1))
    return r, tok


@torch.inference_mode()
def model_level(model):
    rng = random.Random(31)
    a = FastExecutor(model, "cuda", kv_buf=False)
    b = FastExecutor(model, "cuda", kv_buf=True)
    res = dict(prompts=0, rows=0, logits_diff=0, kv_layers_diff=0, oracle_token_mismatch=0)
    for L in (1, 5, 127, 128, 129, 300, 640, 768):
        p = [rng.randrange(150000) for _ in range(L)]
        ra, ta = prefill(a, model, p, 301)
        la = a.last_logits.clone()
        rb, tb = prefill(b, model, p, 301)
        res["logits_diff"] += int(not torch.equal(la, b.last_logits))
        toks = [int(ta.item())]
        for _ in range(300):
            ta = a.run(ra, [toks[-1]])
            la = a.last_logits.clone()
            b.run(rb, [toks[-1]])
            res["rows"] += 1
            res["logits_diff"] += int(not torch.equal(la, b.last_logits))
            toks.append(int(ta.item()))
        res["kv_layers_diff"] += sum(int(not (torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values)))
                                     for x, y in zip(ra.cache.layers, rb.cache.layers))
        res["oracle_token_mismatch"] += int(oracle_tokens(model, p, 301) != toks)
        res["prompts"] += 1
    out("model_level", **res)


def engine_prefix(model):
    import os
    os.environ["TC_EXECUTOR"] = "fast/kvbuf"
    from twoclocks.variants import make_variant
    rng = random.Random(32)
    base = [rng.randrange(150000) for _ in range(800)]
    reqs = [dict(request_id="a", arrival_ms=0, prompt_ids=base[:600], output_tokens=40),
            dict(request_id="b", arrival_ms=0, prompt_ids=base[:300], output_tokens=30),
            dict(request_id="c", arrival_ms=5, prompt_ids=base[:600], output_tokens=35),
            dict(request_id="d", arrival_ms=5, prompt_ids=base[:256] + [1, 2, 3], output_tokens=20),
            dict(request_id="e", arrival_ms=40, prompt_ids=base[:128], output_tokens=300),
            dict(request_id="f", arrival_ms=60, prompt_ids=base[:768], output_tokens=10)]
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8)
    make = lambda: make_variant(ctx, "optimized")  # noqa: E731
    driver.warmup(make)
    eng = make()
    rec = driver.run_replay(eng, reqs)
    oracle = {r["request_id"]: oracle_tokens(model, r["prompt_ids"], r["output_tokens"]) for r in reqs}
    bad = [k for k in oracle if rec["token_ids"][k] != oracle[k]]
    out("engine_prefix", inexact=bad, selftest=eng.counters.get("fast_selftest"), executor=eng.counters.get("executor"),
        prefix_chunks_reused=eng.counters.get("prefix_chunks_reused"), full_hits=eng.counters.get("full_prompt_hits"))
    os.environ.pop("TC_EXECUTOR")


@torch.inference_mode()
def timing(model):
    gen = torch.Generator().manual_seed(9)
    p = torch.randint(0, 150000, (768,), generator=gen).tolist()
    exs = {False: FastExecutor(model, "cuda", kv_buf=False), True: FastExecutor(model, "cuda", kv_buf=True)}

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
        out("timing", what=name, cat=round(statistics.median(x for x, _ in pairs), 2),
            kvbuf=round(statistics.median(y for _, y in pairs), 2), ratio_median=round(statistics.median(ratios), 4),
            ratio_min=round(ratios[0], 4), ratio_max=round(ratios[-1], 4), kvbuf_faster_in=sum(r < 1 for r in ratios))


def main():
    model = load_target()
    model_level(model)
    engine_prefix(model)
    timing(model)


if __name__ == "__main__":
    main()
