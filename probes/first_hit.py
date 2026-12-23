"""Does any first-time cost (Triton compile, cuBLAS heuristics, allocator growth) land inside a timed replay?

In one fresh process, as the judge does: make_engine + driver.warmup, then the same trace twice with fresh
engines. Requests arrive 400 ms apart, so each TTFT is its own prefill. The prompt lengths cover lean-path final
chunks (64..127), graph-path partial chunks, full chunks and one-token prompts. A first-time cost shows as a
replay-1 TTFT much larger than the replay-2 TTFT of the same request.

  python probes/first_hit.py                     # needs a T4; prints FH lines (JSON)
  FH_GAP_MS=0 FH_OUT=40 python probes/first_hit.py    # all requests at once: many batched decode rounds

Results: evidence/r32_final_reverify_batch_default.md, r38 (with batched decode); r14, r17, r20_logits (before).
"""
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks import driver  # noqa: E402
from twoclocks.model import load_target, oracle_tokens  # noqa: E402
from twoclocks.variants import make_variant  # noqa: E402

LENGTHS = [1, 70, 99, 150, 201, 333, 517, 700, 37, 127, 255, 413, 766, 3, 600]


def main():
    model = load_target()
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8)
    rng = random.Random(17)
    gap = int(os.environ.get("FH_GAP_MS", "400"))      # FH_GAP_MS=0 FH_OUT=40: >= 3 concurrent decoders
    n_out = int(os.environ.get("FH_OUT", "3"))
    reqs = [dict(request_id=f"r{i}", arrival_ms=gap * i, prompt_ids=[rng.randrange(150000) for _ in range(L)],
                 output_tokens=n_out) for i, L in enumerate(LENGTHS)]
    make = lambda: make_variant(ctx, "optimized")  # noqa: E731
    driver.warmup(make)
    ttfts = []
    for rep in range(2):
        eng = make()
        rec = driver.run_replay(eng, reqs)
        ttfts.append({k: rec["commit_ms"][k][0] - rec["scheduled_arrival_ms"][k] for k in rec["commit_ms"]})
        counters = dict(eng.counters)
    oracle = {r["request_id"]: oracle_tokens(model, r["prompt_ids"], n_out) for r in reqs}
    exact = all(rec["token_ids"][k] == oracle[k] for k in oracle)
    rows = [dict(rid=r["request_id"], L=len(r["prompt_ids"]), final_chunk=(len(r["prompt_ids"]) - 1) % 128 + 1,
                 ttft1=round(ttfts[0][r["request_id"]], 1), ttft2=round(ttfts[1][r["request_id"]], 1))
            for r in reqs]
    worst = max(rows, key=lambda x: x["ttft1"] - x["ttft2"])
    print("FH", json.dumps(dict(tag="first_hit", executor_env=os.environ.get("TC_EXECUTOR", ""),
                                executor=counters.get("executor"), selftest=counters.get("fast_selftest"),
                                exact=exact, gap_ms=gap, out=n_out,
                                batched_rounds=counters.get("batched_rounds"), batched_rows=counters.get("batched_rows"),
                                worst_excess_ms=round(worst["ttft1"] - worst["ttft2"], 1),
                                worst=worst)), flush=True)
    for r in rows:
        print("FH", json.dumps(dict(tag="row", **r)), flush=True)


if __name__ == "__main__":
    main()
