"""Is a batched decode round bit-identical to single decodes, and how much faster is it?

1. Bitwise: batched rounds vs per-request single decodes (graph path) for B = 2, 3, 5, 8, prompts of
   different lengths, 40 steps: every row's logits identical; tokens of two requests per B equal the oracle.
2. Engine self-test with TC_BATCH=3 (the batched tier must pass on this machine).
3. Timing: one batched round for B requests vs B single decodes (synchronized wall ms), B = 2, 3, 4, 6, 8.

  python probes/batched_decode_check.py          # needs a T4; prints BD lines (JSON)

Results: evidence/r31_batched_decode_stress_ab.md, r32, r38 (adopted version); r30 (first, slower version);
r33 and r34 (parked branches).
"""
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.engine import FastExecutor, Req  # noqa: E402
from twoclocks.model import chunk_spans, load_target, new_cache, oracle_tokens  # noqa: E402


def out(tag, **kw):
    print("BD", json.dumps(dict(tag=tag, **kw)), flush=True)


def prefill(ex, model, p, n_out):
    r = Req("x", p, n_out, 0)
    r.cache = new_cache(model)
    spans = chunk_spans(len(p))
    tok = None
    for j, (s, e) in enumerate(spans):
        tok = ex.run(r, p[s:e], final=(j == len(spans) - 1))
    return r, int(tok.item())


@torch.inference_mode()
def bitwise(model):
    rng = random.Random(41)
    single = FastExecutor(model, "cuda")
    bat = FastExecutor(model, "cuda", batched=True)
    res = dict(rows=0, logits_diff=0, oracle_mismatch=0, oracle_checked=0)
    for B in (2, 3, 5, 8):
        lens = [rng.choice([1, 5, 40, 127, 128, 200, 300, 513, 700]) for _ in range(B)]
        prompts = [[rng.randrange(150000) for _ in range(L)] for L in lens]
        A = [prefill(single, model, p, 41) for p in prompts]
        Bq = [prefill(bat, model, p, 41) for p in prompts]
        toks = [t for _, t in A]
        seqs = [[t] for t in toks]
        for step in range(40):
            ref_rows = []
            for i, (r, _) in enumerate(A):
                single.run(r, [toks[i]])
                ref_rows.append(single.last_logits[0, -1].clone())
            am = bat.run_batched([r for r, _ in Bq], toks)
            got = bat.last_logits
            for i in range(B):
                res["rows"] += 1
                res["logits_diff"] += int(not torch.equal(ref_rows[i], got[i]))
            toks = [int(torch.argmax(x)) for x in ref_rows]
            for i in range(B):
                seqs[i].append(toks[i])
        for i, p in enumerate(prompts[:2]):
            res["oracle_checked"] += 1
            res["oracle_mismatch"] += int(oracle_tokens(model, p, 41) != seqs[i])
    out("bitwise", **res)


def engine_selftest(model):
    os.environ["TC_BATCH"] = "3"
    from twoclocks.variants import make_variant, _SELFTEST
    _SELFTEST.clear()
    t = time.perf_counter()
    e = make_variant(SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8), "optimized")
    out("engine", selftest=e.counters.get("fast_selftest"), executor=e.counters.get("executor"),
        batched=e.exec.batched is not None, batch_threshold=e.batch_threshold, warmup_s=round(time.perf_counter() - t, 1))
    os.environ.pop("TC_BATCH")
    _SELFTEST.clear()


@torch.inference_mode()
def timing(model):
    rng = random.Random(42)
    single = FastExecutor(model, "cuda")
    bat = FastExecutor(model, "cuda", batched=True)
    for B in (2, 3, 4, 6, 8):
        prompts = [[rng.randrange(150000) for _ in range(400)] for _ in range(B)]
        A = [prefill(single, model, p, 200) for p in prompts]
        Bq = [prefill(bat, model, p, 200) for p in prompts]
        ts, tb = [], []
        toks = [t for _, t in A]
        for step in range(25):
            torch.cuda.synchronize()
            t = time.perf_counter()
            for i, (r, _) in enumerate(A):
                int(single.run(r, [toks[i]]).item())
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
            t = time.perf_counter()
            am = bat.run_batched([r for r, _ in Bq], toks)
            [int(x) for x in am.tolist()]
            torch.cuda.synchronize()
            tb.append((time.perf_counter() - t) * 1e3)
        out("timing", B=B, ms_B_singles=round(statistics.median(ts[3:]), 2), ms_batched=round(statistics.median(tb[3:]), 2),
            speedup=round(statistics.median(ts[3:]) / statistics.median(tb[3:]), 2))


def main():
    model = load_target()
    bitwise(model)
    engine_selftest(model)
    timing(model)


if __name__ == "__main__":
    main()
