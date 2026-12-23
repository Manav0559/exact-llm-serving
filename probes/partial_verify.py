"""Are the per-length partial-chunk graphs (engine.PARTIAL_GRAPH_LENS) exact as the engine uses them?

1. Executor build time and GPU memory with and without partial graphs (the first build captures them).
2. For every M in PARTIAL_GRAPH_LENS: a prompt of M tokens (first chunk) and of 256+M tokens (after past);
   final logits and all KV bit-identical between FastExecutor with and without partial graphs, and the
   first 8 tokens equal to the Transformers oracle.
3. Engine self-test and executor counters.

  python probes/partial_verify.py                # needs a T4; prints PV lines (JSON)

Results: evidence/r19_ship.md (oracle check on all 124 cases), evidence/r13_partial_ab.md (first run).
"""
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.engine import PARTIAL_GRAPH_LENS, FastExecutor, Req  # noqa: E402
from twoclocks.model import chunk_spans, load_target, new_cache, oracle_tokens  # noqa: E402


def out(tag, **kw):
    print("PV", json.dumps(dict(tag=tag, **kw)), flush=True)


def prefill(ex, model, p):
    r = Req("x", p, 9, 0)
    r.cache = new_cache(model)
    spans = chunk_spans(len(p))
    tok = None
    for j, (s, e) in enumerate(spans):
        tok = ex.run(r, p[s:e], final=(j == len(spans) - 1))
    return r, tok


@torch.inference_mode()
def main():
    model = load_target()
    torch.cuda.synchronize()
    m0 = torch.cuda.memory_allocated()
    t = time.perf_counter()
    a = FastExecutor(model, "cuda", partial_graphs=False)
    torch.cuda.synchronize()
    t_a = time.perf_counter() - t
    m1 = torch.cuda.memory_allocated()
    t = time.perf_counter()
    b = FastExecutor(model, "cuda", partial_graphs=True)
    torch.cuda.synchronize()
    t_b = time.perf_counter() - t
    m2 = torch.cuda.memory_allocated()
    out("build", without_s=round(t_a, 2), partial_extra_s=round(t_b, 2), base_mib=round((m1 - m0) / 2 ** 20),
        partial_extra_mib=round((m2 - m1) / 2 ** 20), runners=len(b.gM))
    rng = random.Random(13)
    res = dict(cases=0, logits_diff=0, kv_diff=0, oracle_checked=0, oracle_mismatch=0)
    for M in PARTIAL_GRAPH_LENS:
        for past in (0, 256):
            p = [rng.randrange(150000) for _ in range(past + M)]
            ra, ta = prefill(a, model, p)
            la = a.last_logits.clone()
            rb, tb = prefill(b, model, p)
            res["logits_diff"] += int(not torch.equal(la, b.last_logits))
            res["kv_diff"] += int(not all(torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values)
                                          for x, y in zip(ra.cache.layers, rb.cache.layers)))
            res["cases"] += 1
            toks = [int(tb.item())]
            for _ in range(7):
                toks.append(int(b.run(rb, [toks[-1]]).item()))
            res["oracle_checked"] += 1
            res["oracle_mismatch"] += int(oracle_tokens(model, p, 8) != toks)
    out("bitwise", **res)
    from twoclocks.variants import make_variant
    e = make_variant(SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8), "optimized")
    out("engine", selftest=e.counters.get("fast_selftest"), executor=e.counters.get("executor"),
        partial_runners=len(getattr(e.exec, "gM", {})), peak_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20))


if __name__ == "__main__":
    main()
