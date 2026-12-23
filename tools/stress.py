"""Is the engine exact, inside the guards and fast on random traces at the official input bounds?

For each generated trace: oracle (Transformers, one request at a time), baseline replay, optimized replay (fresh
engine each, warmup first, peak memory reset). Prints one TCST line per trace with the exact fraction,
judge-style score and guards, replay time, peak MiB, self-test result and counters. Even traces are Burst, odd
ones Pressure; a seed always gives the same traces.

  python tools/stress.py --traces 10 --seed 1    # needs a T4
  python tools/stress.py --cpu-tiny --traces 4   # CPU: tiny random model (exactness; its timings mean nothing)

Results: seeds 2-21, see "Stress seeds" in evidence/INDEX.md.
"""
import argparse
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
sys.path.insert(0, str(ROOT / "kit" / "benchmark"))

from twoclocks import driver  # noqa: E402
from twoclocks.model import oracle_tokens  # noqa: E402
from twoclocks.variants import make_variant  # noqa: E402

LENGTHS = [1, 2, 3, 17, 127, 128, 129, 200, 255, 256, 257, 384, 511, 512, 640, 767, 768]


def text_pool(rng, vocab, cpu):
    """Token streams to cut prompts from: rotated public text (realistic logits) + random ids."""
    pools = []
    if not cpu:
        from transformers import AutoTokenizer
        from twoclocks.model import TARGET, TARGET_REVISION
        tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
        w = json.loads((ROOT / "kit" / "public-workloads.json").read_text())
        recs = w["records"]
        for i in range(len(recs)):
            ids = tok.encode(w["common"] + "\n".join(recs[i:] + recs[:i]) + "\nNext entry:", add_special_tokens=False)
            pools.append((ids * (800 // len(ids) + 2))[:800])
    for _ in range(4):
        pools.append([rng.randrange(vocab) for _ in range(800)])
    return pools


def make_prompt(rng, pools, prev):
    L = rng.choice(LENGTHS + [rng.randint(1, 768)])
    r = rng.random()
    if prev and r < 0.2:
        return list(rng.choice(prev))                                   # exact repeat
    if prev and r < 0.4:
        base = rng.choice(prev)
        return base[:max(1, min(len(base), L))]                         # shared prefix / prefix of
    if prev and r < 0.5:
        base = list(rng.choice(prev))
        if len(base) > 1:
            i = rng.randrange(len(base))
            base[i] = (base[i] + 1 + rng.randrange(50)) % 150000        # one-token near match
        return base
    pool = rng.choice(pools)
    s = rng.randrange(0, 800 - L + 1)
    return pool[s:s + L]


def make_trace(rng, pools, pressure):
    n = rng.randint(5, 24) if pressure else rng.randint(1, 24)
    reqs, prev = [], []
    for i in range(n):
        p = make_prompt(rng, pools, prev)
        prev.append(p)
        if pressure and i < 4:
            reqs.append(dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=p, output_tokens=rng.randint(12, 64),
                             steady=True))
        else:
            if pressure:
                arr = 0 if i == 4 else rng.choice([0, 0, 40, 100, 160, rng.randint(0, 2000)])
            else:
                arr = rng.choice([0, 0, 0, 80, 160, rng.randint(0, 5000), rng.randint(0, 600)])
            reqs.append(dict(request_id=f"q{i}", arrival_ms=arr, prompt_ids=p, output_tokens=rng.randint(1, 64)))
    return reqs


def set_policy(spec):
    """'round' | 'deadline:<G ms>' | 'roundplus:<extra>', optional '+follow' suffix -> the env knobs
    make_variant reads."""
    os.environ["TC_FOLLOW"] = "1" if spec.endswith("+follow") else "0"
    spec = spec.replace("+follow", "")
    kind, _, arg = spec.partition(":")
    os.environ["TC_POLICY"] = kind
    if kind == "deadline" and arg:
        os.environ["TC_GAP_MS"] = arg
    if kind == "roundplus" and arg:
        os.environ["TC_EXTRA"] = arg


def replay(ctx, variant, reqs, pressure, cuda):
    make = lambda: make_variant(ctx, variant)  # noqa: E731
    driver.warmup(make)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    eng = make()
    t = time.perf_counter()
    rec = driver.run_replay(eng, reqs, pressure=pressure)
    wall = time.perf_counter() - t
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else 0.0
    tr = dict(peak_allocated_mib=round(peak, 1), token_ids=rec["token_ids"],
              scheduled_arrival_ms=rec["scheduled_arrival_ms"], commit_ms=rec["commit_ms"])
    c = dict(getattr(eng, "counters", {}))
    pol = getattr(eng, "policy", None)
    c["built_policy"] = f"{type(pol).__name__}(G={getattr(pol, 'G', '-')},extra={getattr(pol, 'extra', '-')})"
    return tr, wall, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--skip", type=int, default=0, help="generate but do not run the first N traces")
    ap.add_argument("--only", default="", help="comma list of trace indices to run (others generated, skipped)")
    ap.add_argument("--gaps", action="store_true", help="TCGAP line: both metrics + top token gaps of ours")
    ap.add_argument("--cpu-tiny", action="store_true")
    ap.add_argument("--policies", default="round",
                    help="comma list of optimized policies to compare on the same traces, e.g. "
                         "round,deadline:150,deadline:250,roundplus:2")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    if a.cpu_tiny:
        sys.path.insert(0, str(ROOT / "tests"))
        from test_engine import tiny_model
        model, device, vocab = tiny_model(5), "cpu", 512
    else:
        from twoclocks.model import load_target
        model, device, vocab = load_target("cuda"), "cuda", 150000
    eos = model.generation_config.eos_token_id if hasattr(model, "generation_config") else 0
    eos = eos[0] if isinstance(eos, list) else (eos or 0)
    ctx = SimpleNamespace(target=model, device=device, eos_id=int(eos), max_active=8)
    pools = text_pool(rng, vocab, a.cpu_tiny)
    pols = [p.strip() for p in a.policies.split(",") if p.strip()]
    totals = {p: {False: [], True: []} for p in pols}
    for t in range(a.traces):
        pressure = t % 2 == 1
        reqs = make_trace(rng, pools, pressure)
        if t < a.skip or (a.only and t not in {int(x) for x in a.only.split(",")}):
            continue
        oracle = {r["request_id"]: oracle_tokens(model, r["prompt_ids"], r["output_tokens"], device=device) for r in reqs}
        steady = {r["request_id"] for r in reqs if r.get("steady")} if pressure else set()
        mb_tr, wb, _ = replay(ctx, "baseline", reqs, pressure, device == "cuda")
        mb = driver.trial_metrics(mb_tr, steady, oracle)
        lens = sorted(len(r["prompt_ids"]) for r in reqs)
        if device == "cuda":
            print("TCMEM", t, "alloc_mib", round(torch.cuda.memory_allocated() / 2 ** 20), "reserved_mib",
                  round(torch.cuda.memory_reserved() / 2 ** 20), "n", len(reqs), "max_out",
                  max(r["output_tokens"] for r in reqs), flush=True)
        for pol in pols:
            set_policy(pol)
            mo_tr, wo, co = replay(ctx, "optimized", reqs, pressure, device == "cuda")
            mo = driver.trial_metrics(mo_tr, steady, oracle)
            sc = driver.score_family([mb], [mo], pressure)
            totals[pol][pressure].append(sc["score"])
            bad = [k for k in oracle if mo_tr["token_ids"][k] != oracle[k]]
            first_bad = None
            if bad:
                k = bad[0]
                got, exp = mo_tr["token_ids"][k], oracle[k]
                pos = next(i for i, (x, y) in enumerate(zip(got, exp)) if x != y) if len(got) == len(exp) else -1
                first_bad = dict(rid=k, pos=pos, got=got[pos] if pos >= 0 else None, exp=exp[pos] if pos >= 0 else None,
                                 prompt_len=len(next(r for r in reqs if r["request_id"] == k)["prompt_ids"]))
            print("TCST", json.dumps(dict(
                trace=t, policy=pol, family="pressure" if pressure else "burst", n=len(reqs),
                prompt_len_min_max=[lens[0], lens[-1]],
                exact_opt=mo["exact_fraction"], exact_base=mb["exact_fraction"], first_bad=first_bad,
                ratio=round(sc["ratio"], 3), score=round(sc["score"], 2), guard_makespan=sc["guard_makespan"],
                guard_ttft=sc["guard_ttft"], wall_s=[round(wb, 1), round(wo, 1)], peak_mib=mo_tr["peak_allocated_mib"],
                selftest=co.get("fast_selftest"), built=co.get("built_policy"),
                prefix_reused=co.get("prefix_chunks_reused"), follower_tokens=co.get("follower_tokens"),
                batched_rounds=co.get("batched_rounds", 0), batched_rows=co.get("batched_rows", 0),
                executor=co.get("executor"),
                full_hits=co.get("full_prompt_hits"))), flush=True)
            if a.gaps:
                def top_gaps(tr, k=5):
                    g = []
                    for rid, cm in tr["commit_ms"].items():
                        if pressure and rid not in steady:
                            continue
                        g += [(round(cm[j] - cm[j - 1], 1), round(cm[j - 1], 1), rid, j) for j in range(1, len(cm))]
                    return sorted(g, reverse=True)[:k]
                keep = lambda m: {k: v for k, v in m.items() if isinstance(v, (int, float))}  # noqa: E731
                print("TCGAP", json.dumps(dict(trace=t, base=keep(mb), opt=keep(mo), top_opt=top_gaps(mo_tr),
                                               top_base=top_gaps(mb_tr, 3))), flush=True)
    for pol in pols:
        for fam, xs in (("burst", totals[pol][False]), ("pressure", totals[pol][True])):
            if xs:
                print("TCST_SUMMARY", pol, fam, "mean_score", round(sum(xs) / len(xs), 2), "n", len(xs), flush=True)


if __name__ == "__main__":
    main()
