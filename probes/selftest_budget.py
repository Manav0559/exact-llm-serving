"""T4 check of the self-test time budget and out-of-memory cleanup (branch selftest-budget).

  python probes/selftest_budget.py
Three fresh-cache cases on the real model, each followed by an exact replay of one envelope trace (vocab 151643,
oracle on the GPU): (a) normal: tier 1 passes, engine fast/batch; (b) tier 1 fails by injection with budget 0:
the engine must use "solo"; (c) tier 1 raises OutOfMemoryError by injection: graphs freed, next tier
fast/batch/nobatch. Prints SB lines (JSON).
"""
import json, os, random, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
import torch  # noqa: E402
from types import SimpleNamespace  # noqa: E402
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
        t = time.time(); eng = submission.make_engine(ctx, "optimized"); torch.cuda.synchronize(); warm = time.time() - t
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
