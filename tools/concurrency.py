"""How do both clocks, the speedup and exactness change with the number of requests (4 to 12, at most 8 active)?

  python tools/concurrency.py                  # needs a T4
  python tools/concurrency.py --cpu-tiny --out /tmp/concurrency.json    # CPU: tiny random model (exactness only)

Test A sends all requests at once; test B lets long prompts join four running replies. Result: evidence/r48_request_count.md
"""
import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tests")]
from stress import replay, text_pool  # noqa: E402
from twoclocks import driver  # noqa: E402
from twoclocks.model import oracle_tokens  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-tiny", action="store_true")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out", default="concurrency.json")
    a = ap.parse_args()
    if a.cpu_tiny:
        from test_engine import tiny_model
        model, dev, vocab = tiny_model(5), "cpu", 512
    else:
        from twoclocks.model import load_target
        model, dev, vocab = load_target("cuda"), "cuda", 150000
    ctx = SimpleNamespace(target=model, device=dev, eos_id=0, max_active=8)
    pools = text_pool(random.Random(7), vocab, a.cpu_tiny)
    # request i starts at its own place in the text, so no two prompts share a first chunk
    cut = lambda i, L: (pools[i % len(pools)][(i // len(pools)) * 13 + 1:] + pools[i % len(pools)])[:L]  # noqa: E731
    traces = {}
    for n in (4, 6, 8, 10, 12):
        traces["A", n] = [dict(request_id=f"a{i}", arrival_ms=0, prompt_ids=cut(i, 256), output_tokens=32) for i in range(n)]
        traces["B", n] = [dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=cut(i, 128), output_tokens=48, steady=True)
                          for i in range(4)] + [dict(request_id=f"p{i}", arrival_ms=0, prompt_ids=cut(i, 768), output_tokens=16)
                                                for i in range(4, n)]
    for k, rs in traces.items():
        assert len({tuple(r["prompt_ids"][:128]) for r in rs}) == len(rs), k
        assert all(len(r["prompt_ids"]) in (128, 256, 768) for r in rs)
    seen, oracle = {}, {}
    for k, rs in traces.items():
        for r in rs:
            key = (tuple(r["prompt_ids"]), r["output_tokens"])
            if key not in seen:
                seen[key] = oracle_tokens(model, r["prompt_ids"], r["output_tokens"], dev)
            oracle[k, r["request_id"]] = seen[key]
    print("oracle ready", flush=True)
    rows = []
    for t in range(a.trials):
        for k, rs in traces.items():
            for v in ("baseline", "optimized"):
                rec, wall, c = replay(ctx, v, rs, k[0] == "B", dev == "cuda")
                cm, sc = rec["commit_ms"], rec["scheduled_arrival_ms"]
                ids = [r["request_id"] for r in rs]
                gaps = {i: max(y - x for x, y in zip(cm[i], cm[i][1:])) for i in ids}
                watch = [r["request_id"] for r in rs if r.get("steady")] or ids
                ends = sorted(x[-1] for x in cm.values())
                row = dict(test=k[0], n=k[1], variant=v, trial=t,
                           exact=sum(rec["token_ids"][i] == oracle[k, i] for i in ids), requests=len(ids),
                           p95_ttft_ms=driver.p95([cm[i][0] - sc[i] for i in ids]), p95_gap_ms=driver.p95([gaps[i] for i in watch]),
                           makespan_ms=ends[-1] - min(sc.values()), peak_mib=rec["peak_allocated_mib"],
                           counters={x: c.get(x) for x in ("batched_rounds", "batched_rows", "forwards_decode", "forwards_prefill",
                                                            "prefix_chunks_reused", "executor", "fast_selftest")},
                           commit_ms=cm, scheduled_ms=sc)
                rows.append(row)
                print("CC", json.dumps({x: y for x, y in row.items() if x not in ("commit_ms", "scheduled_ms")}), flush=True)
    env = dict(gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=torch.__version__)
    Path(a.out).write_text(json.dumps(dict(environment=env, rows=rows)))
    print("done", env, flush=True)


if __name__ == "__main__":
    main()
