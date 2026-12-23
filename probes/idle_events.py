"""How long is the GPU idle between two forwards in a real replay (no profiler)?

Brackets each forward with CUDA events. The GPU time from the end of forward i to the start of forward i+1 is
time without queued work: scheduler, .item() sync, emit, Python, driver loop, launch latency. For each public
workload (3 replays, after the judge-style warmup) it reports the GPU span, the summed idle time and its share,
and the median and p90 idle time per boundary. Decision rule fixed in advance: launch forwards ahead of the
host only if idle is at least ~3% of the replay.

  python probes/idle_events.py                   # needs a T4; prints IE lines (JSON)

Result: evidence/r21_idle.md (0.7% idle, so nothing was built).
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
            # gaps over 50 ms are the driver waiting for arrivals, not overhead
            inner = [g for g in gaps if g < 50]
            print("IE", json.dumps(dict(workload=w, trial=trial, forwards=len(evs), span_ms=round(span, 1),
                                        busy_ms=round(sum(busy), 1), idle_inner_ms=round(sum(inner), 1),
                                        idle_frac=round(sum(inner) / span, 4), waits_over_50ms=len(gaps) - len(inner),
                                        median_gap_ms=round(statistics.median(inner), 3),
                                        p90_gap_ms=round(sorted(inner)[int(0.9 * (len(inner) - 1))], 3))), flush=True)


if __name__ == "__main__":
    main()
