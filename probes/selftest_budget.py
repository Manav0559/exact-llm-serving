"""Does the warmup self-test fall back correctly when its time budget is used up or a tier runs out of memory?

Three cases on the real model, each with a fresh self-test cache and followed by an exact replay of one Pressure
trace at the official bounds:
  normal    : tier 1 passes, the engine uses fast/batch;
  budget0   : tier 1 fails by injection with budget 0, the engine must use "solo";
  oom_tier1 : tier 1 raises OutOfMemoryError by injection, graphs are freed and the next tier is used.

  python probes/selftest_budget.py               # needs a T4; prints SB lines (JSON)

Result: evidence/r44_selftest_budget.md
"""
import json
import os
import random
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
import torch  # noqa: E402

from twoclocks import driver, graphs, selftest, variants  # noqa: E402
from twoclocks.model import load_target, oracle_tokens  # noqa: E402
from test_engine import envelope_trace  # noqa: E402
import submission  # noqa: E402

model = load_target()
ctx = SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8)
reqs = envelope_trace(random.Random(91), True, vocab=151643)
oracle = {r["request_id"]: oracle_tokens(model, r["prompt_ids"], r["output_tokens"], device="cuda") for r in reqs}
real = selftest.fast_selftest


def case(name, fake=None, budget=None):
    variants._SELFTEST.clear()
    if budget is not None:
        os.environ["TC_SELFTEST_BUDGET_S"] = str(budget)
    if fake:
        selftest.fast_selftest = fake
    try:
        t = time.time()
        eng = submission.make_engine(ctx, "optimized")
        torch.cuda.synchronize()
        warm = time.time() - t
    finally:
        selftest.fast_selftest = real
        os.environ.pop("TC_SELFTEST_BUDGET_S", None)
    rec = driver.run_replay(submission.make_engine(ctx, "optimized"), reqs, pressure=True)
    bad = [k for k in oracle if rec["token_ids"][k] != oracle[k]]
    print("SB", json.dumps({"case": name, "executor": eng.counters.get("executor"), "selftest": eng.counters.get("fast_selftest"),
                            "warm_s": round(warm, 1), "n": len(reqs), "exact": not bad,
                            "graphs_cached": sum(1 for k in graphs._CACHE if k[1] != "lean")}), flush=True)


case("normal")
case("budget0", fake=lambda m, d, b: "fail:injected", budget=0)
n = []


def oom_once(m, d, b):
    n.append(1)
    if len(n) == 1:
        raise torch.cuda.OutOfMemoryError("injected")
    return real(m, d, b)


case("oom_tier1", fake=oom_once)
