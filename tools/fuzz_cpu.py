"""CPU fuzzer: the real driver + engine on a tiny random Qwen2, every token checked against the batch-1 oracle.

  conda run -n tc python tools/fuzz_cpu.py --seeds 0-49 [--minutes 20]

Each seed draws an adversarial trace (shapes chosen to stress batching, prefix reuse, cache growth and
the pressure trigger) and an engine configuration (batch threshold, follower mode, last-row logits,
cache growth step). Prints one JSON line per case and a summary; exits 1 on any mismatch or error.
"""
import argparse, importlib, json, os, random, sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import torch  # noqa: E402
torch.set_num_threads(1)
from test_engine import tiny_model, ctx_for  # noqa: E402
from twoclocks import driver  # noqa: E402
from twoclocks.model import oracle_tokens  # noqa: E402

SHAPES = ["oscillate", "same_prompt", "one_token", "long_ctx", "burst", "staggered", "pressure", "mixed", "limits", "fractional"]


def trace(rng, shape, vocab):
    base = [rng.randrange(1, vocab) for _ in range(800)]
    reqs = []
    def add(p, out, t, **kw):
        reqs.append(dict(request_id="r%d" % len(reqs), arrival_ms=t, prompt_ids=p, output_tokens=out, **kw))
    if shape == "oscillate":          # decoding count flips around the batch threshold
        for i in range(6):
            add([rng.randrange(1, vocab) for _ in range(rng.choice([3, 17, 40]))], rng.choice([1, 2, 3, 9, 14]), i * 3)
    elif shape == "same_prompt":      # identical prompts and prefixes entering one batch
        p = base[:rng.choice([1, 2, 127, 128, 129])]
        for i in range(rng.randint(3, 8)):
            add(list(p) if rng.random() < .7 else p[:-1] + [rng.randrange(1, vocab)] if len(p) > 1 else list(p), rng.randint(1, 10), 0)
    elif shape == "one_token":        # minimal prompts and budgets
        for i in range(rng.randint(2, 8)):
            add([rng.randrange(1, vocab)], rng.choice([1, 1, 2]), rng.choice([0, 0, 1]))
    elif shape == "long_ctx":         # long prompts, long outputs: cache growth during batched rounds
        for i in range(rng.randint(3, 5)):
            add(base[:rng.choice([255, 256, 257, 511, 640])], rng.randint(8, 24), rng.choice([0, 2]))
    elif shape == "burst":
        for i in range(8):
            add([rng.randrange(1, vocab) for _ in range(rng.randint(1, 60))], rng.randint(1, 12), 0)
    elif shape == "staggered":        # finishes in the middle of batched rounds
        for i in range(7):
            add([rng.randrange(1, vocab) for _ in range(rng.randint(2, 30))], i + 1, rng.choice([0, 1, 2]))
    elif shape == "pressure":
        for i in range(rng.randint(3, 6)):
            add([rng.randrange(1, vocab) for _ in range(rng.randint(4, 40))], rng.randint(6, 14), 0, steady=True)
        for i in range(rng.randint(2, 5)):
            add(base[:rng.randint(50, 300)], rng.randint(1, 6), rng.choice([0, 5, 30]))
    elif shape == "limits":           # contract limits: prompts up to 768, outputs up to 64, 8 active
        for i in range(8):
            add(base[:rng.choice([768, 767, 640, 1])], rng.choice([64, 63, 1, 33]), rng.choice([0, 0, 0.5]))
    elif shape == "fractional":       # fractional and equal arrival times, as in Streaming Pressure
        for i in range(rng.randint(3, 9)):
            add([rng.randrange(1, vocab) for _ in range(rng.randint(1, 90))], rng.randint(1, 20),
                rng.choice([0.0, 0.25, 0.25, 1.5, 7.125, 7.125]))
    else:
        for i in range(rng.randint(1, 10)):
            L = rng.choice([1, 2, 5, 64, 128, 129, 300])
            add(base[:L] if rng.random() < .5 else [rng.randrange(1, vocab) for _ in range(L)], rng.randint(1, 16), rng.choice([0, 0, 3, 10]))
    return reqs


ENVS = [("TC_BATCH", ["2", "3", "4", "8"]), ("TC_FOLLOW", ["0", "1"]), ("TC_FINAL_LOGITS", ["", "last"])]


FAULTS = ["none", "none", "batched", "decode_graph", "chunk_graph", "both_graphs", "all_tiers"]


class _Broken:
    """A segment runner that returns wrong tokens and logits, so the warmup self-test must reject it."""
    def __init__(self, real):
        self.real = real

    def run(self, ids, cache, need_logits=True):
        am = self.real.run(ids, cache, need_logits=need_logits)
        if am is None:
            return None
        self.logits = self.real.logits + 1
        return (am + 1) % 512


def inject(fault):
    """Install a fault; returns an undo function."""
    from twoclocks import batched_decode, graphs, selftest
    undo = []
    if fault == "batched":
        real = batched_decode.BatchedDecoder.run
        def broken(self, caches, toks):
            am, logits = real(self, caches, toks)
            return (am + 1) % 512, logits + 1
        batched_decode.BatchedDecoder.run = broken
        undo.append(lambda: setattr(batched_decode.BatchedDecoder, "run", real))
    elif fault in ("decode_graph", "chunk_graph", "both_graphs"):
        lens = {"decode_graph": (1,), "chunk_graph": (128,), "both_graphs": (1, 128)}[fault]
        real_get = graphs.get_runner
        graphs.get_runner = lambda m, L, eager=False, fused=frozenset(), **kw: (
            _Broken(real_get(m, L, eager, fused, **kw)) if L in lens else real_get(m, L, eager, fused, **kw))
        undo.append(lambda: setattr(graphs, "get_runner", real_get))
        os.environ["TC_EXECUTOR"] = "fast-eager"
        undo.append(lambda: os.environ.pop("TC_EXECUTOR", None))
    elif fault == "all_tiers":
        real_st = selftest.fast_selftest
        def boom(*a, **k):
            raise RuntimeError("injected self-test failure")
        selftest.fast_selftest = boom
        undo.append(lambda: setattr(selftest, "fast_selftest", real_st))
    return lambda: [u() for u in reversed(undo)]


def run_case(seed):
    rng = random.Random(seed)
    shape = SHAPES[seed % len(SHAPES)]
    env = {k: rng.choice(v) for k, v in ENVS}
    variant = rng.choice(["optimized", "optimized", "optimized", "ablation"])
    fault = rng.choice(FAULTS)
    grow = rng.choice([None, 1, 3])
    for k, v in env.items():
        if v:
            os.environ[k] = v
        else:
            os.environ.pop(k, None)
    import twoclocks.lean as lean, twoclocks.variants as variants
    importlib.reload(variants)
    variants._SELFTEST.clear()
    if grow:
        lean.KV_GROW = grow
        lean.DEC_ATTN_GROW = grow
    model = tiny_model(seed % 7)
    reqs = trace(rng, shape, 512)
    pressure = any(r.get("steady") for r in reqs)
    oracle = {r["request_id"]: oracle_tokens(model, r["prompt_ids"], r["output_tokens"], device="cpu") for r in reqs}
    out = dict(seed=seed, shape=shape, env=env, grow=grow, n=len(reqs), variant=variant, fault=fault)
    undo = inject(fault)
    try:
        variants._SELFTEST.clear()
        eng = variants.make_variant(ctx_for(model), variant)
        rec = driver.run_replay(eng, reqs, pressure=pressure, time_limit_s=300)
        bad = [k for k in oracle if rec["token_ids"][k] != oracle[k]]
        out.update(ok=not bad, bad=bad, executor=eng.counters.get("executor"), selftest=str(eng.counters.get("fast_selftest"))[:120],
                   batched_rounds=eng.counters.get("batched_rounds"), follower=eng.counters.get("follower_tokens"))
    except Exception as exc:
        out.update(ok=False, error="%s: %s" % (type(exc).__name__, str(exc)[:300]), tb=traceback.format_exc()[-800:])
    finally:
        undo()
        variants._SELFTEST.clear()
        if grow:
            importlib.reload(lean)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-31")
    ap.add_argument("--minutes", type=float, default=1e9)
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    t0, fails, done = time.time(), 0, 0
    for s in seeds:
        if time.time() - t0 > a.minutes * 60:
            break
        r = run_case(s)
        done += 1
        fails += not r["ok"]
        print("FZ", json.dumps(r), flush=True)
    print("SUMMARY", json.dumps(dict(cases=done, failures=fails, seconds=round(time.time() - t0))), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
