"""How do the scheduling policies compare on the public and random traces? (virtual time)

  python tools/sim_policies.py [--fast-decode 12 --fast-chunk 25 ...]        # CPU only

The baseline runs with the reference engine's costs, the policies with the fast path's costs. The default costs
are early estimates; tools/diag_traces.py uses T4-measured costs and gave the numbers in evidence/.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twoclocks.engine import BaselinePolicy, Engine  # noqa: E402
from twoclocks.policies import DeadlinePolicy, RoundPlusPolicy  # noqa: E402
from twoclocks.sim import Costs, FakeCache, simulate  # noqa: E402


def public_traces():
    w = json.loads((ROOT / "kit/public-workloads.json").read_text())
    enc = {t: [1000 * (t + 1) + i for i in range(170)] for t in range(len(w["records"]))}

    def mk(row):
        ids = enc[row["topic"]]
        L = row["prompt_tokens"]
        return dict(request_id=row["request_id"], arrival_ms=row["arrival_ms"],
                    prompt_ids=(ids * (L // len(ids) + 1))[:L], output_tokens=row["output_tokens"],
                    steady=row.get("steady", False))
    return [mk(r) for r in w["burst"]], [mk(r) for r in w["pressure"]]


def random_trace(rng, pressure, shared=False):
    n = rng.randint(5 if pressure else 1, 24)
    reqs = []
    base = [rng.randrange(10 ** 6) for _ in range(768)]
    for i in range(n):
        L = rng.choice([1, 17, 64, 128, 200, 256, 384, 512, 640, 768])
        p = base[:L] if shared and rng.random() < 0.5 else [rng.randrange(10 ** 6) for _ in range(L)]
        reqs.append(dict(request_id=f"q{i}", arrival_ms=rng.choice([0, 0, 30, 80, 150, 400, 1000]),
                         prompt_ids=p, output_tokens=rng.randint(1, 64)))
    if pressure:
        for i in range(4):
            reqs[i].update(steady=True, arrival_ms=0, output_tokens=rng.randint(12, 64))
        reqs[4]["arrival_ms"] = 0
    return reqs


def run(policy_factory, reqs, pressure, costs, prefix):
    def make(model, clock):
        return Engine(model, "cpu", 8, policy_factory(), prefix_cache=prefix, clock=lambda: clock.t * 1e3,
                      cache_factory=FakeCache)
    return simulate(make, reqs, pressure, costs)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-decode", type=float, default=25)
    ap.add_argument("--base-chunk", type=float, default=30)
    ap.add_argument("--fast-decode", type=float, default=12)
    ap.add_argument("--fast-chunk", type=float, default=25)
    ap.add_argument("--gaps", type=float, nargs="+", default=[0, 80, 120, 160, 240, 400])
    ap.add_argument("--random", type=int, default=20)
    ap.add_argument("--rounds", type=float, nargs="*", default=[])
    a = ap.parse_args()
    cb = Costs(decode_ms=a.base_decode, chunk_ms=a.base_chunk, chunk_per_ctx_ms=20, step_overhead_ms=3)
    cf = Costs(decode_ms=a.fast_decode, chunk_ms=a.fast_chunk)
    burst, pressure = public_traces()
    rng = random.Random(7)
    traces = [("public-burst", burst, False), ("public-pressure", pressure, True)]
    traces += [(f"rand-burst-{i}", random_trace(rng, False, shared=i % 2 == 1), False) for i in range(a.random)]
    traces += [(f"rand-pressure-{i}", random_trace(rng, True, shared=i % 2 == 1), True) for i in range(a.random)]
    variants = {"refOrder+fast+prefix": (BaselinePolicy, True)}
    for G in a.gaps:
        variants[f"deadline-G{G:g}"] = (lambda G=G: DeadlinePolicy(gap_ms=G, decode_ms=a.fast_decode,
                                                                  chunk_ms=a.fast_chunk), True)
    for e in (1, 2, 3):
        variants[f"roundplus-e{e}"] = (lambda e=e: RoundPlusPolicy(extra=e), True)
    for k in a.rounds:
        variants[f"deadline-k{k:g}"] = (lambda k=k: DeadlinePolicy(gap_rounds=k, decode_ms=a.fast_decode,
                                                                 chunk_ms=a.fast_chunk), True)
    print(f"{'variant':22s} {'pubB ratio':>10s} {'pubP ratio':>10s} {'B pts':>6s} {'P pts':>6s} {'guard fails':>11s}")
    for name, (pf, prefix) in variants.items():
        pts = {False: [], True: []}
        ratios = {}
        fails = 0
        for tname, reqs, pr in traces:
            mb = run(BaselinePolicy, reqs, pr, cb, False)
            mo = run(pf, reqs, pr, cf, prefix)
            key = "p95_worst_gap_ms" if pr else "p95_ttft_ms"
            ok = mo["makespan_ms"] <= 1.25 * mb["makespan_ms"] and (not pr or mo["p95_ttft_ms"] <= 1.25 * mb["p95_ttft_ms"])
            fails += not ok
            r = mb[key] / max(mo[key], 1e-3)
            pts[pr].append(20 * min(1, r / 2) if ok else 0)
            if tname.startswith("public"):
                ratios[pr] = r
        print(f"{name:22s} {ratios[False]:10.2f} {ratios[True]:10.2f} {sum(pts[False]) / len(pts[False]):6.1f} "
              f"{sum(pts[True]) / len(pts[True]):6.1f} {fails:11d}")


if __name__ == "__main__":
    main()
