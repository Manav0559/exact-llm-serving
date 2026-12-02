"""T4 measurement (no profiler): GPU idle between consecutive forwards in real replays.

Wraps the engine's executor so each forward is bracketed by CUDA events recorded on the stream. The GPU
time from the end event of forward i to the start event of forward i+1 is time the GPU had no forward
queued (host work: scheduler, .item() sync, emit, Python, driver loop, launch latency). Reports, per
public workload (3 replays each, after the judge-style warmup): total replay GPU span, summed idle, idle
fraction, median/p90 idle per boundary. Decision rule (fixed in advance): build host run-ahead only if
idle >= ~3% of replay time.

  python probes/idle_events.py              # prints IE lines (JSON)
"""
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from twoclocks import driver  # noqa: E402
from twoclocks.model import load_target  # noqa: E402
from twoclocks.variants import make_variant  # noqa: E402


def main():
    from practice import public_inputs
    model = load_target()
    inputs = public_inputs(ROOT / "public-inputs.json")
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8)
    for w in ("burst", "pressure"):
        for trial in range(3):
            make = lambda: make_variant(ctx, "optimized")  # noqa: E731
            driver.warmup(make)
            eng = make()
            evs = []
            orig = eng.exec.run

            def run(req, ids, final=True, _orig=orig):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                r = _orig(req, ids, final)
                e.record()
                evs.append((s, e, len(ids)))
                return r

            eng.exec.run = run
            driver.run_replay(eng, inputs[w], pressure=(w == "pressure"))
            torch.cuda.synchronize()
            busy = [s.elapsed_time(e) for s, e, _ in evs]
            gaps = [evs[i][1].elapsed_time(evs[i + 1][0]) for i in range(len(evs) - 1)]
            span = evs[0][0].elapsed_time(evs[-1][1])
            # boundaries inside a step (no driver sleep): ignore gaps > 50 ms (waiting for arrivals)
            inner = [g for g in gaps if g < 50]
            print("IE", json.dumps(dict(workload=w, trial=trial, forwards=len(evs), span_ms=round(span, 1),
                                        busy_ms=round(sum(busy), 1), idle_inner_ms=round(sum(inner), 1),
                                        idle_frac=round(sum(inner) / span, 4), waits_over_50ms=len(gaps) - len(inner),
                                        median_gap_ms=round(statistics.median(inner), 3),
                                        p90_gap_ms=round(sorted(inner)[int(0.9 * (len(inner) - 1))], 3))), flush=True)


if __name__ == "__main__":
    main()
