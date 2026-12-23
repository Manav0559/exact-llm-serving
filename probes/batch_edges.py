"""Does exact batched decode stay exact on the traces most likely to break it?

Each case runs the baseline and the optimized engine, checks every request against the oracle, and reports
the judge-style score, guards, peak memory and batched-round counters. Cases:
  flip23       : 2 long decoders + short requests arriving every 30 ms, so the decoder count flips 2 <-> 3+ often
  max_ctx8     : 8 requests with 768-token prompts and 64 outputs at t=0 (8 decoders at maximum context)
  prefix_batch : 12 requests sharing a 512-token prefix with different suffixes (prefix reuse inside batched rounds)
  grow_small   : mixed prompt lengths with KV_GROW = DEC_ATTN_GROW = 1 (buffer growth on nearly every batched step)
  follow_batch : TC_FOLLOW=1 with repeated prompts among batched decoders
  last_logits  : TC_FINAL_LOGITS=last with 10 requests (the other logits convention, oracle switched too)

  python probes/batch_edges.py [case ...]        # needs a T4; prints BE lines (JSON)

Result: evidence/r39_batch_edges_colab.md
"""
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twoclocks import driver, lean  # noqa: E402
from twoclocks.model import load_target, oracle_tokens  # noqa: E402
from twoclocks.variants import make_variant  # noqa: E402


def req(i, arr, p, n, steady=False):
    return dict(request_id=f"r{i}", arrival_ms=arr, prompt_ids=p, output_tokens=n, steady=steady)


def cases(rng):
    R = lambda n: [rng.randrange(150000) for _ in range(n)]  # noqa: E731
    out = {}
    flip = [req(0, 0, R(64), 64), req(1, 0, R(200), 64)]
    flip += [req(2 + i, 30 * i, R(rng.choice([1, 16, 40])), rng.choice([2, 3, 4])) for i in range(24)]
    out["flip23"] = (False, flip, {})
    out["max_ctx8"] = (False, [req(i, 0, R(768), 64) for i in range(8)], {})
    base = R(512)
    out["prefix_batch"] = (False, [req(i, 15 * i, base + R(rng.choice([1, 7, 64, 129, 256])), rng.randint(16, 64))
                                   for i in range(12)], {})
    lens = [1, 63, 128, 129, 255, 256, 257, 384, 511, 640, 700, 768]
    out["grow_small"] = (False, [req(i, rng.choice([0, 0, rng.randint(0, 2000)]), R(L), rng.randint(8, 64))
                                 for i, L in enumerate(lens)], {"grow": 1})
    p1, p2 = R(300), R(129)
    fol = [req(i, 20 * i, (p1 if i % 2 == 0 else p2), 48) for i in range(8)] + [req(8 + i, 50, R(100), 40) for i in range(4)]
    out["follow_batch"] = (False, fol, {"TC_FOLLOW": "1"})
    out["last_logits"] = (False, [req(i, rng.choice([0, 100, 400]), R(rng.choice([1, 128, 300, 768])), 48) for i in range(10)],
                          {"TC_FINAL_LOGITS": "last"})
    return out


def main():
    model = load_target()
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8)
    rng = random.Random(2026)
    kv0, da0 = lean.KV_GROW, lean.DEC_ATTN_GROW
    only = set(sys.argv[1:])
    for name, (pressure, reqs, env) in cases(rng).items():
        if only and name not in only:
            continue
        saved = {k: os.environ.get(k) for k in env if k != "grow"}
        for k, v in env.items():
            if k != "grow":
                os.environ[k] = v
        if "grow" in env:
            lean.KV_GROW = lean.DEC_ATTN_GROW = env["grow"]
        try:
            oracle = {r["request_id"]: oracle_tokens(model, r["prompt_ids"], r["output_tokens"]) for r in reqs}
            steady = {r["request_id"] for r in reqs if r.get("steady")}
            ms = {}
            for v in ("baseline", "optimized"):
                make = lambda: make_variant(ctx, v)  # noqa: E731
                driver.warmup(make)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                eng = make()
                t = time.perf_counter()
                rec = driver.run_replay(eng, reqs, pressure=pressure)
                wall = time.perf_counter() - t
                m = driver.trial_metrics(dict(scheduled_arrival_ms=rec["scheduled_arrival_ms"], commit_ms=rec["commit_ms"],
                                              token_ids=rec["token_ids"]), steady, oracle)
                m.update(wall_s=round(wall, 1), peak_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20),
                         executor=eng.counters.get("executor"), selftest=eng.counters.get("fast_selftest"),
                         batched_rounds=eng.counters.get("batched_rounds"), batched_rows=eng.counters.get("batched_rows"),
                         follower_tokens=eng.counters.get("follower_tokens"))
                ms[v] = m
            sc = driver.score_family([ms["baseline"]], [ms["optimized"]], pressure)
            o = ms["optimized"]
            print("BE", json.dumps(dict(case=name, n=len(reqs), exact_opt=o["exact_fraction"],
                                        exact_base=ms["baseline"]["exact_fraction"], ratio=round(sc["ratio"], 3),
                                        score=round(sc["score"], 2), guard_makespan=sc["guard_makespan"],
                                        guard_ttft=sc["guard_ttft"], wall_s=[ms["baseline"]["wall_s"], o["wall_s"]],
                                        peak_mib=o["peak_mib"], executor=o["executor"], selftest=o["selftest"],
                                        batched_rounds=o["batched_rounds"], batched_rows=o["batched_rows"],
                                        follower_tokens=o["follower_tokens"], env=env)), flush=True)
        except Exception as exc:  # one failing case must not hide the others
            import traceback
            traceback.print_exc()
            print("BE", json.dumps(dict(case=name, error="%s: %s" % (type(exc).__name__, exc))), flush=True)
        finally:
            lean.KV_GROW, lean.DEC_ATTN_GROW = kv0, da0
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    main()
