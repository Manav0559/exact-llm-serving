"""Which scheduling policy scores best on the stress traces, and which request sets the p95? (virtual time)

Regenerates the traces of tools/stress.py (same seeds; text prompts are replaced by distinct fake token
streams, which keeps every repeat and shared prefix), replays the baseline and the optimized policies with
T4-measured costs, and prints the ratio per trace and the mean score per policy. --detail also explains the
p95 request of each Burst trace.

  python tools/diag_traces.py --seeds 1 --traces 10 --detail         # CPU only
  python tools/diag_traces.py --seeds 1 2 3 --traces 10 --fast 17.5,25.7 --policies round deadline:150 batched:3

Policy names: round, deadline:<gap ms>, slackmax, roundslack, incumbent (each with optional key=value settings),
batched:<threshold>, batchedtab:... and batchedm:... (batched decode with measured round times); "+follow" may be
added to a name. See policy_factory.
Results: evidence/r20_sched_sim.md, r29_sim_batched_decode.md, r33_batched_append_decision.md.
"""
import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from stress import make_trace  # noqa: E402
from twoclocks import driver  # noqa: E402
from twoclocks.engine import BaselinePolicy, Engine  # noqa: E402
from twoclocks.sim import Costs, FakeCache, VirtualClock, FakeTimedModel  # noqa: E402

N_TEXT_POOLS = 8          # records in kit/public-workloads.json

BASE = Costs(decode_ms=37.0, decode_per_ctx_ms=0.0, chunk_ms=40.0, chunk_per_ctx_ms=3.0, step_overhead_ms=1.0)
FAST = Costs(decode_ms=19.0, decode_per_ctx_ms=4.0, chunk_ms=28.0, chunk_per_ctx_ms=4.0, step_overhead_ms=1.0)


def traces(seed, n):
    rng = random.Random(seed)
    pools = [[10 ** 6 * (i + 1) + j for j in range(800)] for i in range(N_TEXT_POOLS)]
    for _ in range(4):
        pools.append([rng.randrange(150000) for _ in range(800)])
    return [(t, t % 2 == 1, make_trace(rng, pools, t % 2 == 1)) for t in range(n)]


class BatchedRoundSim:
    """Simulation-only cost model of exact batched decode (results in evidence/r29_sim_batched_decode.md,
    constants from evidence/r29_batched_gemv_b1_lmhead.md): round order, but when at least
    T requests are decoding, all their decodes run as ONE batched forward whose cost is
      layers' GEMVs  12.4 ms x (3.1 + 0.057 (B-1))   (batched kernel ~3.1x one cuBLAS M=1 at B=1, ~3.5x at 8)
      lm_head         2.4 ms x (1 + (B-1)/7)         (4.5 ms at B=1 -> 9.0 at B=8, scaled to the profile)
      per row         3.0 ms + 4 ms per 1k context   (norms, RoPE, attention, KV: stay per request)
    then the tokens are committed in admission order; then one prefill chunk as usual. GEMV constants are
    T4 measurements before launch tuning (tune_scale < 1 models a faster kernel)."""

    name = "batched"

    def __init__(self, threshold: int, tune_scale: float = 1.0, table: dict | None = None):
        self.T, self.s, self.table = threshold, tune_scale, table

    def round_ms(self, decs):
        """Measured table (batchedtab:): T4 round wall per B from probes/batched_decode_check.py, linear
        interpolation between measured B, plus the context term per row (attention grows with context)."""
        B = len(decs)
        ks = sorted(self.table)
        if B <= ks[0]:
            base = self.table[ks[0]]
        elif B >= ks[-1]:
            base = self.table[ks[-1]] + (B - ks[-1]) * (self.table[ks[-1]] - self.table[ks[-2]]) / (ks[-1] - ks[-2])
        else:
            lo = max(k for k in ks if k <= B)
            hi = min(k for k in ks if k >= B)
            base = self.table[lo] if lo == hi else self.table[lo] + (B - lo) * (self.table[hi] - self.table[lo]) / (hi - lo)
        return base + sum(4.0 * r.cache.n / 1000 for r in decs)

    def pick_admit(self, queue, eng):
        return queue[0]

    def run_step(self, eng, emit):
        decs = [r for r in eng.active if r.decoding and r.out]
        if len(decs) >= self.T:
            B = len(decs)
            if self.table:
                ms = self.round_ms(decs)
            else:
                ms = (12.4 * (3.1 + 0.057 * (B - 1)) + 2.4 * (1 + (B - 1) / 7)) * self.s
                ms += sum(3.0 + 4.0 * r.cache.n / 1000 for r in decs)
            clock = eng.model.clock
            clock.t += ms / 1000
            saved = eng.model.c
            eng.model.c = Costs(decode_ms=0.0, decode_per_ctx_ms=0.0, chunk_ms=saved.chunk_ms,
                                chunk_per_ctx_ms=saved.chunk_per_ctx_ms, step_overhead_ms=saved.step_overhead_ms)
            for r in decs:
                eng.decode(r, emit)
            eng.model.c = saved
        else:
            for r in decs:
                eng.decode(r, emit)
        for r in eng.active:
            if r.prefilling:
                eng.prefill_chunk(r, emit)
                break


class MeasuredBatchedSim(BatchedRoundSim):
    """BatchedRoundSim with the round cost taken from measured T4 round times (probes/batched_decode_check.py,
    B = 2, 3, 4, 6, 8; linear in between, 400-token contexts), scaled by FAST.decode_ms / single_ms so a
    batched round and a single decode are on the same machine model."""

    name = "batchedm"

    def __init__(self, threshold: int, times: dict, single_ms: float):
        super().__init__(threshold)
        self.t, self.single = times, single_ms

    def round_ms(self, B):
        ks = sorted(self.t)
        B = min(max(B, ks[0]), ks[-1])
        lo = max(k for k in ks if k <= B)
        hi = min(k for k in ks if k >= B)
        ms = self.t[lo] if lo == hi else self.t[lo] + (self.t[hi] - self.t[lo]) * (B - lo) / (hi - lo)
        return ms * FAST.decode_ms / self.single

    def run_step(self, eng, emit):
        decs = [r for r in eng.active if r.decoding and r.out]
        if len(decs) >= self.T:
            eng.model.clock.t += self.round_ms(len(decs)) / 1000
            saved = eng.model.c
            eng.model.c = Costs(decode_ms=0.0, decode_per_ctx_ms=0.0, chunk_ms=saved.chunk_ms,
                                chunk_per_ctx_ms=saved.chunk_per_ctx_ms, step_overhead_ms=saved.step_overhead_ms)
            for r in decs:
                eng.decode(r, emit)
            eng.model.c = saved
        else:
            for r in decs:
                eng.decode(r, emit)
        for r in eng.active:
            if r.prefilling:
                eng.prefill_chunk(r, emit)
                break


def policy_factory(name):
    from twoclocks import policies
    if name == "round":
        return BaselinePolicy
    if name.startswith("deadline:"):
        G = float(name.split(":")[1])
        return lambda: policies.DeadlinePolicy(gap_ms=G, decode_ms=FAST.decode_ms, chunk_ms=FAST.chunk_ms)
    if name.startswith("slackmax"):
        arg = name.partition(":")[2]
        kw = {}
        for part in filter(None, arg.split(",")):
            k, v = part.split("=")
            kw[k] = v if k == "ratchet" else float(v)
        return lambda: policies.SlackMaxPolicy(decode_ms=FAST.decode_ms, chunk_ms=FAST.chunk_ms,
                                               base_decode_ms=BASE.decode_ms, base_chunk_ms=BASE.chunk_ms, **kw)
    if name.startswith("roundslack"):
        kw = {k: float(v) for k, v in (part.split("=") for part in filter(None, name.partition(":")[2].split(",")))}
        return lambda: policies.RoundSlackPolicy(decode_ms=FAST.decode_ms, chunk_ms=FAST.chunk_ms, **kw)
    if name.startswith("batched:"):
        parts = name.split(":")[1].split(",")
        T = int(parts[0])
        scale = float(parts[1]) if len(parts) > 1 else 1.0
        return lambda: BatchedRoundSim(T, scale)
    if name.startswith("batchedtab:"):                    # batchedtab:T:2=34.4/3=42.4/4=42.9/6=61.1/8=81.3
        _, T, tab = name.split(":")
        table = {int(k): float(v) for k, v in (kv.split("=") for kv in tab.split("/"))}
        return lambda: BatchedRoundSim(int(T), 1.0, table)
    if name.startswith("batchedm:"):            # batchedm:T,b2,b3,b4,b6,b8 (measured round ms; singles 17.85 ms)
        v = [float(x) for x in name.split(":")[1].split(",")]
        times = dict(zip((2, 3, 4, 6, 8), v[1:6]))
        return lambda: MeasuredBatchedSim(int(v[0]), times, 17.85)
    if name.startswith("incumbent"):
        kw = {k: float(v) for k, v in (part.split("=") for part in filter(None, name.partition(":")[2].split(",")))}
        hold = kw.pop("hold", 0.0)
        return lambda: policies.IncumbentPolicy(hold_ms=hold, decode_ms=FAST.decode_ms, chunk_ms=FAST.chunk_ms, **kw)
    raise ValueError(name)


def sim(pf, reqs, pressure, costs, prefix, follow=False):
    clock = VirtualClock()
    model = FakeTimedModel(clock, costs)
    eng = Engine(model, "cpu", 8, pf(), prefix_cache=prefix, clock=lambda: clock.t * 1e3, cache_factory=FakeCache,
                 follow=follow)
    rec = driver.run_replay(eng, reqs, pressure=pressure, clock=clock, sleep=clock.sleep,
                            on_step=lambda *_: clock.sleep(costs.step_overhead_ms / 1000))
    steady = {r["request_id"] for r in reqs if r.get("steady")} if pressure else set()
    m = driver.trial_metrics(dict(scheduled_arrival_ms=rec["scheduled_arrival_ms"], commit_ms=rec["commit_ms"],
                                  token_ids=rec["token_ids"]), steady, None)
    return rec, m, eng


def anatomy(reqs, rec, eng):
    """For the request that sets p95 TTFT: arrival, admission wait, chunks, decodes interleaved."""
    sched, commits = rec["scheduled_arrival_ms"], rec["commit_ms"]
    ttft = {k: commits[k][0] - sched[k] for k in commits}
    k = sorted(ttft, key=ttft.get)[int(-(-0.95 * len(ttft) // 1)) - 1]
    r = next(x for x in reqs if x["request_id"] == k)
    t0, t1 = sched[k], commits[k][0]
    acts = [(t, a, rid) for (t, a, rid) in eng.trace if t0 <= t <= t1]
    own = sum(1 for _, a, rid in acts if a == "P" and rid == k)
    other_p = sum(1 for _, a, rid in acts if a == "P" and rid != k)
    dec = sum(1 for _, a, _ in acts if a == "D")
    return (f"p95 req {k}: arr {t0:.0f} len {len(r['prompt_ids'])} ttft {t1 - t0:.0f} | in window: own chunks {own}, "
            f"other chunks {other_p}, decodes {dec}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--traces", type=int, default=10)
    ap.add_argument("--policies", nargs="+", default=["round"])
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--fast", default=None, help="decode,chunk ms of our engine (default 19,28)")
    ap.add_argument("--base", default=None, help="decode,chunk ms of the reference engine (default 37,40)")
    a = ap.parse_args()
    global FAST, BASE
    if a.fast:
        d, c = map(float, a.fast.split(","))
        FAST = Costs(decode_ms=d, decode_per_ctx_ms=FAST.decode_per_ctx_ms, chunk_ms=c,
                     chunk_per_ctx_ms=FAST.chunk_per_ctx_ms, step_overhead_ms=FAST.step_overhead_ms)
    if a.base:
        d, c = map(float, a.base.split(","))
        BASE = Costs(decode_ms=d, decode_per_ctx_ms=BASE.decode_per_ctx_ms, chunk_ms=c,
                     chunk_per_ctx_ms=BASE.chunk_per_ctx_ms, step_overhead_ms=BASE.step_overhead_ms)
    tot = {p: {False: [], True: []} for p in a.policies}
    for seed in a.seeds:
        for t, pressure, reqs in traces(seed, a.traces):
            recb, mb, engb = sim(lambda: BaselinePolicy(), reqs, pressure, BASE, False)
            line = [f"s{seed} t{t} {'P' if pressure else 'B'} n={len(reqs):2d}"]
            for p in a.policies:
                rec, mo, eng = sim(policy_factory(p.replace("+follow", "")), reqs, pressure, FAST, True,
                                   follow=p.endswith("+follow"))
                sc = driver.score_family([mb], [mo], pressure)
                tot[p][pressure].append(sc["score"])
                g = "" if sc["guard_makespan"] and sc["guard_ttft"] else "G!"
                line.append(f"{p}: {sc['ratio']:.2f}{g}")
                if a.detail and not pressure and p == a.policies[0]:
                    line.append("\n    base " + anatomy(reqs, recb, engb) + "\n    opt  " + anatomy(reqs, rec, eng))
            print("  ".join(line))
    for p in a.policies:
        b, q = tot[p][False], tot[p][True]
        print(f"SUMMARY {p:28s} burst {sum(b) / len(b):6.2f}  pressure {sum(q) / len(q):6.2f}  "
              f"avg {(sum(b) / len(b) + sum(q) / len(q)) / 2:6.2f}  (n={len(b)}+{len(q)})")


if __name__ == "__main__":
    main()
