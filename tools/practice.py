"""Run the public practice experiment and write practice.json (raw), summary.json and traces.json to results/.

  python tools/practice.py                       # needs a T4; run after kit/benchmark/setup_t4.py
  python tools/practice.py --trials 1 --tag try  # short run, written to results/try/

Variants: baseline (published reference engine), optimized and ablation. Every trial builds a fresh engine and
is checked against the oracle (one request at a time through the Transformers forward).
Check the output with tools/check_results.py. The official run is in results/.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kit" / "benchmark"))

from twoclocks import driver  # noqa: E402
from twoclocks.model import TARGET, TARGET_REVISION, load_target, oracle_tokens  # noqa: E402
from twoclocks.variants import make_variant  # noqa: E402


def public_inputs(path: Path | None):
    if path and path.exists():
        return json.loads(path.read_text())
    from prepare_inputs import prepare
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    return prepare(json.loads((ROOT / "kit" / "public-workloads.json").read_text()), tok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "practice.json")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=["baseline", "optimized", "ablation"])
    ap.add_argument("--workloads", nargs="+", default=["burst", "pressure"])
    ap.add_argument("--tag", default="", help="write summary/traces under results/<tag>/ (experiments)")
    a = ap.parse_args()
    if a.tag:
        a.out = a.out.parent / a.tag / a.out.name
    a.out.parent.mkdir(parents=True, exist_ok=True)

    import transformers
    model = load_target("cuda")
    eos = model.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=int(eos), max_active=8)
    inputs = public_inputs(a.inputs)

    t = time.time()
    oracle = {r["request_id"]: oracle_tokens(model, r["prompt_ids"], r["output_tokens"])
              for w in a.workloads for r in inputs[w]}
    print(f"oracle computed in {time.time() - t:.1f}s", flush=True)

    cpu = platform.processor() or ""
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    raw = dict(environment=dict(gpu=torch.cuda.get_device_name(0), cpu=cpu, cpu_count=os.cpu_count(),
                                torch=torch.__version__,
                                transformers=transformers.__version__, target_revision=TARGET_REVISION),
               workloads={})
    summary, traces = {}, {}
    for w in a.workloads:
        reqs = inputs[w]
        pressure = w == "pressure"
        steady = {r["request_id"] for r in reqs if r.get("steady")} if pressure else set()
        raw["workloads"][w] = {v: {"trials": []} for v in a.variants}
        metrics = {v: [] for v in a.variants}
        for trial in range(a.trials):
            for v in a.variants:            # interleave variants across trials to spread drift
                make = lambda: make_variant(ctx, v)  # noqa: E731
                driver.warmup(make)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                eng = make()
                rec = driver.run_replay(eng, reqs, pressure=pressure)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() / 2 ** 20
                tr = dict(peak_allocated_mib=round(peak, 1), token_ids=rec["token_ids"],
                          scheduled_arrival_ms=rec["scheduled_arrival_ms"], commit_ms=rec["commit_ms"])
                raw["workloads"][w][v]["trials"].append(tr)
                m = driver.trial_metrics(tr, steady, oracle)
                m.update(steps=rec["steps"], counters=dict(getattr(eng, "counters", {})))
                metrics[v].append(m)
                traces.setdefault(w, {}).setdefault(v, []).append(dict(trace=getattr(eng, "trace", []),
                                                                       trigger_ms=rec["trigger_ms"]))
                print(w, v, trial, json.dumps({k: (round(x, 2) if isinstance(x, float) else x)
                                               for k, x in m.items()}), flush=True)
        summary[w] = dict(per_trial=metrics)
        if "baseline" in metrics:
            for v in a.variants:
                if v != "baseline":
                    summary[w][f"judge_style_{v}"] = driver.score_family(metrics["baseline"], metrics[v], pressure)
    a.out.write_text(json.dumps(raw, indent=1))
    (a.out.parent / "summary.json").write_text(json.dumps(summary, indent=1))
    (a.out.parent / "traces.json").write_text(json.dumps(traces))
    for w in summary:
        for k, v in summary[w].items():
            if k.startswith("judge_style"):
                print(w, k, json.dumps(v))


if __name__ == "__main__":
    main()
