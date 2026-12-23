"""Does the engine stay exact, inside the guards and in memory at the edges of the official input bounds?

Each case runs the baseline and the optimized engine, checks every request against the oracle, and reports
the judge-style score, guards, peak memory and wall time (the limit is 90 s). Cases:
  same768x24   : 24 requests, the same 768-token prompt, 64 tokens each, all at t=0 (prefix store + queue)
  ones24       : 24 one-token prompts, 64 tokens each
  max_mix      : 24 requests, lengths 1..768 incl. 127/128/129/255/256/257, outputs 1..64, arrivals 0..5000
  nested       : prompts that are prefixes of each other at aligned and non-aligned boundaries
  pressure_max : 4 steady streams (64 tokens) + 20 triggered 768-token prompts at offset 0
  late_single  : one 700-token request arriving at 5000 ms (the engine is idle until then)

  python probes/edge_cases.py                    # needs a T4; prints EC lines (JSON)

Results: evidence/r38_ship_on_kaggle.md (with batched decode), evidence/r22_robust.md (before it).
"""
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twoclocks import driver  # noqa: E402
from twoclocks.model import load_target, oracle_tokens  # noqa: E402
from twoclocks.variants import make_variant  # noqa: E402


def req(i, arr, p, n, steady=False):
    return dict(request_id=f"r{i}", arrival_ms=arr, prompt_ids=p, output_tokens=n, steady=steady)


def cases(rng):
    base = [rng.randrange(150000) for _ in range(768)]
    out = {}
    out["same768x24"] = (False, [req(i, 0, base, 64) for i in range(24)])
    out["ones24"] = (False, [req(i, 0, [rng.randrange(150000)], 64) for i in range(24)])
    lens = [1, 2, 63, 64, 127, 128, 129, 255, 256, 257, 383, 384, 385, 511, 512, 513, 639, 640, 641, 700, 766, 767,
            768, 300]
    out["max_mix"] = (False, [req(i, rng.choice([0, 0, 0, rng.randint(0, 5000)]),
                                  [rng.randrange(150000) for _ in range(L)], rng.randint(1, 64))
                              for i, L in enumerate(lens)])
    out["nested"] = (False, [req(i, 10 * i, base[:L], rng.randint(1, 64))
                             for i, L in enumerate([768, 640, 512, 384, 256, 128, 700, 600, 300, 129, 127, 1, 768, 256])])
    steady = [req(i, 0, [rng.randrange(150000) for _ in range(rng.choice([1, 128, 300]))], 64, True) for i in range(4)]
    out["pressure_max"] = (True, steady + [req(4 + i, 0, [rng.randrange(150000) for _ in range(768)], rng.randint(1, 64))
                                           for i in range(20)])
    out["late_single"] = (False, [req(0, 5000, base[:700], 64)])
    return out


def main():
    model = load_target()
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8)
    rng = random.Random(99)
    for name, (pressure, reqs) in cases(rng).items():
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
                     executor=eng.counters.get("executor"), selftest=eng.counters.get("fast_selftest"))
            ms[v] = m
        sc = driver.score_family([ms["baseline"]], [ms["optimized"]], pressure)
        print("EC", json.dumps(dict(case=name, n=len(reqs), exact_opt=ms["optimized"]["exact_fraction"],
                                    exact_base=ms["baseline"]["exact_fraction"], ratio=round(sc["ratio"], 3),
                                    score=round(sc["score"], 2), guard_makespan=sc["guard_makespan"],
                                    guard_ttft=sc["guard_ttft"], wall_s=[ms["baseline"]["wall_s"], ms["optimized"]["wall_s"]],
                                    peak_mib=ms["optimized"]["peak_mib"], executor=ms["optimized"]["executor"],
                                    selftest=ms["optimized"]["selftest"])), flush=True)


if __name__ == "__main__":
    main()
