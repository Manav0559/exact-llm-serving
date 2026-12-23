"""Replay one small trace with the optimized engine and print, per request, exactness and timestamps.

  python tools/live_check.py                          # needs a T4; mini-trace from the public workloads
  python tools/live_check.py --trace FILE             # any trace file (see formats below)
  python tools/live_check.py --trace FILE --baseline  # also run the baseline for comparison
  python tools/live_check.py --tiny --out /tmp/live.json    # CPU: tiny random model

Trace formats accepted by --trace:
  - tokenized inputs: {"burst": [request, ...], "pressure": [request, ...]} (as written by
    kit/benchmark/prepare_inputs.py), or a single list of requests;
    request = {request_id, arrival_ms, prompt_ids, output_tokens[, steady]};
  - the published manifest format ({"common", "records", "burst", "pressure"}), tokenized here.
A workload whose requests carry steady=true is replayed with the Pressure trigger (the first 4th-token
commit of a steady stream releases the other requests at trigger + arrival_ms).

The default mini-trace approximates the one described in kit/evaluation.md: the four shortest public Burst
requests; then the four public steady streams plus the first two long Pressure prompts.
Writes results/live/live_check.json unless --out is given. Exit code 1 if an optimized output is not exact.
Results: results/live/ (Colab T4); evidence/r46_live_check.md (Kaggle rehearsal).
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kit" / "benchmark"))

from twoclocks import driver  # noqa: E402
from twoclocks.model import oracle_tokens  # noqa: E402
from twoclocks.variants import make_variant  # noqa: E402


def tokenize_manifest(manifest):
    from prepare_inputs import prepare
    from transformers import AutoTokenizer
    from twoclocks.model import TARGET, TARGET_REVISION
    return prepare(manifest, AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION))


def load_trace(path: Path | None, inputs: Path) -> dict:
    if path is not None:
        d = json.loads(path.read_text())
        if isinstance(d, list):
            return {"trace": d}
        if "records" in d:
            d = tokenize_manifest(d)
        return {k: v for k, v in d.items() if isinstance(v, list)}
    pub = json.loads(inputs.read_text()) if inputs.exists() else \
        tokenize_manifest(json.loads((ROOT / "kit" / "public-workloads.json").read_text()))
    burst = sorted(pub["burst"], key=lambda r: (len(r["prompt_ids"]), r["arrival_ms"]))[:4]
    burst = sorted(burst, key=lambda r: r["arrival_ms"])
    steady = [r for r in pub["pressure"] if r.get("steady")][:4]
    longp = [r for r in pub["pressure"] if not r.get("steady")][:2]
    return {"burst_mini": burst, "pressure_mini": steady + longp}


def tiny_setup():
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      tie_word_embeddings=True)
    m = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(8)
    import random
    rng = random.Random(1)
    base = [rng.randrange(512) for _ in range(800)]
    burst = [dict(request_id=f"b{i}", arrival_ms=a, prompt_ids=base[i * 7:i * 7 + L], output_tokens=8)
             for i, (a, L) in enumerate([(0, 128), (0, 100), (20, 128), (40, 60)])]
    pres = [dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=base[100 + i:228 + i], output_tokens=24, steady=True)
            for i in range(4)]
    pres += [dict(request_id=f"p{i}", arrival_ms=10 * i, prompt_ids=base[i:768 + i], output_tokens=6) for i in range(2)]
    return m, "cpu", {"burst_mini": burst, "pressure_mini": pres}


def per_request(reqs, rec, oracle):
    rows = []
    for r in reqs:
        k = r["request_id"]
        c = rec["commit_ms"][k]
        s = rec["scheduled_arrival_ms"].get(k)
        gaps = [b - a for a, b in zip(c, c[1:])]
        rows.append(dict(request_id=k, steady=bool(r.get("steady")), prompt_len=len(r["prompt_ids"]),
                         tokens=len(rec["token_ids"][k]), exact=rec["token_ids"][k] == oracle[k],
                         scheduled_ms=None if s is None else round(s, 1),
                         ttft_ms=None if s is None or not c else round(c[0] - s, 1),
                         worst_gap_ms=round(max(gaps), 1) if gaps else None,
                         commit_ms=[round(x, 1) for x in c]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path)
    ap.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    ap.add_argument("--baseline", action="store_true", help="also replay the baseline variant")
    ap.add_argument("--tiny", action="store_true", help="CPU smoke run on a tiny random model")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "live" / "live_check.json")
    a = ap.parse_args()
    if a.tiny:
        model, device, workloads = tiny_setup()
        eos = 0
    else:
        from twoclocks.model import load_target
        model, device = load_target("cuda"), "cuda"
        eos = model.generation_config.eos_token_id
        eos = eos[0] if isinstance(eos, list) else eos
        workloads = load_trace(a.trace, a.inputs)
    ctx = SimpleNamespace(target=model, device=device, eos_id=int(eos), max_active=8)
    variants = (["baseline"] if a.baseline else []) + ["optimized"]
    out = {}
    for w, reqs in workloads.items():
        pressure = any(r.get("steady") for r in reqs)
        steady = {r["request_id"] for r in reqs if r.get("steady")}
        out[w] = {}
        recs = {}
        for v in variants:
            make = lambda: make_variant(ctx, v)  # noqa: E731
            driver.warmup(make)
            eng = make()
            recs[v] = (driver.run_replay(eng, reqs, pressure=pressure), dict(eng.counters))
        t = time.time()
        oracle = {r["request_id"]: oracle_tokens(model, r["prompt_ids"], r["output_tokens"], device=device)
                  for r in reqs}
        print(f"\n=== {w} ({'pressure' if pressure else 'burst'}, {len(reqs)} requests; "
              f"oracle {time.time() - t:.1f}s)")
        for v in variants:
            rec, counters = recs[v]
            rows = per_request(reqs, rec, oracle)
            m = driver.trial_metrics(dict(scheduled_arrival_ms=rec["scheduled_arrival_ms"], commit_ms=rec["commit_ms"],
                                          token_ids=rec["token_ids"]), steady, oracle)
            out[w][v] = dict(metrics=m, counters=counters, requests=rows, steps=rec["steps"],
                             trigger_ms=rec["trigger_ms"])
            print(f"--- {v}: exact {m['exact_fraction']:.3f} | p95 TTFT {m['p95_ttft_ms']:.1f} ms"
                  + (f" | p95 worst steady gap {m['p95_worst_gap_ms']:.1f} ms" if "p95_worst_gap_ms" in m else "")
                  + f" | makespan {m['makespan_ms']:.1f} ms | steps {rec['steps']}"
                  + (f" | trigger at {rec['trigger_ms']:.1f} ms" if rec["trigger_ms"] is not None else ""))
            print(f"{'request':>10} {'steady':>6} {'prompt':>6} {'tok':>4} {'exact':>5} {'sched':>8} {'ttft':>7} "
                  f"{'worstgap':>8}  first commits (ms)")
            for r in rows:
                print(f"{r['request_id']:>10} {str(r['steady']):>6} {r['prompt_len']:>6} {r['tokens']:>4} "
                      f"{str(r['exact']):>5} {r['scheduled_ms']!s:>8} {r['ttft_ms']!s:>7} {r['worst_gap_ms']!s:>8}  "
                      f"{r['commit_ms'][:6]}")
            keys = ("executor", "fast_selftest", "final_logits", "forwards_prefill", "forwards_decode",
                    "prefix_chunks_reused", "full_prompt_hits", "calib_decode_ms", "calib_chunk_ms")
            print("counters:", json.dumps({k: counters[k] for k in keys if k in counters}))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {a.out}")
    ok = all(out[w]["optimized"]["metrics"]["exact_fraction"] == 1.0 for w in out)
    print("ALL OPTIMIZED OUTPUTS EXACT" if ok else "INEXACT OUTPUT - see the table above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
