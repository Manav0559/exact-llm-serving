"""Which order of work is best for the goal 0.25 x first-token time + 0.75 x longest pause?

  python tools/weighted_goal.py     # CPU, about 2 s; virtual time, both public workloads, no model

Every round decodes all running replies (batched from 3 on) and then reads k prompt chunks. k = 1 is the shipped order,
k = 0.5 reads one chunk every second round, k = inf finishes prefill first. The goal is given in milliseconds and with
both times divided by the baseline. Costs are T4 measurements. Result: evidence/r50_weighted_goal.md
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twoclocks import driver  # noqa: E402
from twoclocks.engine import BaselinePolicy, Engine  # noqa: E402
from twoclocks.sim import Costs, FakeCache, FakeTimedModel, VirtualClock  # noqa: E402

ROUND_MS = {3: 42.4, 4: 42.9, 5: 52.0, 6: 61.1, 7: 71.2, 8: 81.3}     # batched round, evidence/r32
OURS = Costs(17.5, 0, 24.5, 0, .5)
BASE = Costs(36.5, 0, 41, 0, .5)


class ChunksPerRound:
    name = "chunks_per_round"

    def __init__(self, k):
        self.k, self.rounds = k, 0

    def pick_admit(self, queue, engine):
        return queue[0]

    def run_step(self, engine, emit):
        ready = [r for r in engine.active if r.decoding and r.out]
        if self.k == math.inf and any(r.prefilling for r in engine.active):
            ready = []
        if len(ready) >= 3:
            engine.model.clock.t += ROUND_MS[len(ready)] / 1e3
            saved, engine.model.c = engine.model.c, Costs(0, 0, engine.model.c.chunk_ms, 0, .5)
            for r in ready:
                engine.decode(r, emit)
            engine.model.c = saved
        else:
            for r in ready:
                engine.decode(r, emit)
        n = self.k
        if n < 1:
            self.rounds += 1
            n = 1 if self.rounds % round(1 / self.k) == 0 or not ready else 0
        elif n == math.inf:
            n = 1
        for _ in range(n):
            waiting = [r for r in engine.active if r.prefilling]
            if not waiting:
                break
            engine.prefill_chunk(waiting[0], emit)


def run(records, pressure, policy, costs, max_active=8, prefix=True):
    reqs = [dict(request_id=r["request_id"], arrival_ms=r["arrival_ms"], output_tokens=r["output_tokens"],
                 prompt_ids=[10 ** 6 * (r["topic"] + 1) + j for j in range(r["prompt_tokens"])],
                 steady=r.get("steady", False)) for r in records]
    clock = VirtualClock()
    engine = Engine(FakeTimedModel(clock, costs), "cpu", max_active, policy, prefix_cache=prefix,
                    clock=lambda: clock() * 1e3, cache_factory=FakeCache)
    rec = driver.run_replay(engine, reqs, pressure=pressure, clock=clock, sleep=clock.sleep,
                            on_step=lambda *_: clock.sleep(.0005))
    commit, arrival = rec["commit_ms"], rec["scheduled_arrival_ms"]
    watched = [r["request_id"] for r in reqs if r["steady"]] or list(commit)
    return (driver.p95([commit[r][0] - arrival[r] for r in commit]),
            driver.p95([max(b - a for a, b in zip(commit[r], commit[r][1:])) for r in watched]))


def main():
    workloads = json.loads((ROOT / "kit" / "public-workloads.json").read_text())
    for name in ("burst", "pressure"):
        base = run(workloads[name], name == "pressure", BaselinePolicy(), BASE, prefix=False)
        print(f"{name}: baseline first token {base[0]:.0f} ms, longest pause {base[1]:.0f} ms")
        for cap in (8, 6, 4):
            for k in (.25, .5, 1, 2, 3, 4, 6, math.inf):
                ttft, gap = run(workloads[name], name == "pressure", ChunksPerRound(k), OURS, cap)
                print(f"  active {cap}  k={k:<4}  first token {ttft:5.0f}  pause {gap:4.0f}  goal ms {.25 * ttft + .75 * gap:5.0f}"
                      f"  goal relative {.25 * ttft / base[0] + .75 * gap / base[1]:.3f}")


if __name__ == "__main__":
    main()
