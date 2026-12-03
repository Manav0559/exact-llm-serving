"""T4 check: does any first-time cost (Triton compile/specialization, cuBLAS heuristics, allocator growth)
land inside a timed replay? In one fresh process, as the judge does: make_engine + driver.warmup, then
replay the same trace twice with fresh engines. Requests arrive 400 ms apart so each TTFT is its own
prefill. Prompt lengths are chosen so final chunks hit lean-path lengths (64..127, not multiples of 16),
graph-path partial lengths, full chunks and 1-token prompts. A first-hit cost shows up as replay-1 TTFT
much larger than replay-2 TTFT for the same request.

  TC_EXECUTOR=fast/fused python probes/first_hit.py     # prints FH lines (JSON)
"""
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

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
