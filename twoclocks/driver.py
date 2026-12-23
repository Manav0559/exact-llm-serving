"""Practice replay driver, written to the published driver contract.

- Before each timed replay: warm up a separate engine on two fixed requests (untimed).
- Then a fresh engine and a host monotonic clock. Before every step, pass all due arrivals in
  scheduled-time order (ties by fixture order). Timestamps are taken inside emit().
- Pressure: requests flagged `steady` arrive at 0; the others are held until the first instant any
  steady stream commits its 4th token, then released at trigger + their fixture offset.
- If no delivered work remains, wait for the next release. Stop after every budget is met.
"""
from __future__ import annotations

import math
import time
from typing import Callable

WARMUP = [dict(request_id="warm-a", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
          dict(request_id="warm-b", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3)]
REPLAY_LIMIT_S = 90.0


class ContractError(RuntimeError):
    pass


def _strip(r):
    """The fields an engine may see (hides `steady`)."""
    return dict(request_id=r["request_id"], arrival_ms=r["arrival_ms"], prompt_ids=list(r["prompt_ids"]),
                output_tokens=r["output_tokens"])


def run_replay(engine, requests: list[dict], pressure: bool = False, on_step: Callable | None = None,
               time_limit_s: float = REPLAY_LIMIT_S, clock: Callable[[], float] | None = None,
               sleep: Callable[[float], None] | None = None) -> dict:
    """Replay `requests` (fixture order) through `engine`. Returns raw per-request records: token ids, scheduled
    arrival (ms) and commit times (ms). Raises ContractError if the engine breaks the contract (wrong id or
    type, too many tokens, more than 8 commits per request in one step, over the time limit)."""
    order = {r["request_id"]: i for i, r in enumerate(requests)}
    budget = {r["request_id"]: r["output_tokens"] for r in requests}
    held = [r for r in requests if pressure and not r.get("steady", False)]
    steady = {r["request_id"] for r in requests if r.get("steady", False)} if pressure else set()
    pending = [dict(r, _sched=float(r["arrival_ms"])) for r in requests if not (pressure and not r.get("steady"))]
    tokens = {r["request_id"]: [] for r in requests}
    commits = {r["request_id"]: [] for r in requests}
    sched = {r["request_id"]: float(r["arrival_ms"]) for r in pending}
    delivered: set[str] = set()
    state = dict(trigger=None, step_counts={})
    clock = clock or time.perf_counter      # seconds; a simulator can pass a virtual clock
    sleep = sleep or time.sleep
    t0 = clock()

    def now_ms():
        return (clock() - t0) * 1e3

    def emit(rid, tok):
        t = now_ms()
        if not isinstance(rid, str) or rid not in delivered:
            raise ContractError(f"emit for undelivered request {rid!r}")
        if type(tok) is not int:
            raise ContractError(f"token for {rid} is {type(tok).__name__}, not int")
        if len(tokens[rid]) >= budget[rid]:
            raise ContractError(f"{rid} exceeded its budget of {budget[rid]}")
        c = state["step_counts"].get(rid, 0) + 1
        if c > 8:
            raise ContractError(f"{rid}: more than 8 commits in one step")
        state["step_counts"][rid] = c
        tokens[rid].append(tok)
        commits[rid].append(t)
        if pressure and state["trigger"] is None and rid in steady and len(tokens[rid]) == 4:
            state["trigger"] = t
            for h in held:
                s = t + float(h["arrival_ms"])
                pending.append(dict(h, _sched=s))
                sched[h["request_id"]] = s

    def done():
        return all(len(tokens[k]) == budget[k] for k in budget)

    steps = 0
    while not done():
        if now_ms() > time_limit_s * 1e3:
            raise ContractError("replay exceeded the 90 s limit")
        t = now_ms()
        due = sorted((p for p in pending if p["_sched"] <= t), key=lambda p: (p["_sched"], order[p["request_id"]]))
        for p in due:
            pending.remove(p)
            delivered.add(p["request_id"])
        busy = any(len(tokens[k]) < budget[k] for k in delivered)
        if not due and not busy:
            if not pending:
                raise ContractError("no delivered work and nothing pending, but budgets unmet")
            wait = min(p["_sched"] for p in pending) - now_ms()
            if wait > 0:
                sleep(wait / 1e3)
            continue
        state["step_counts"] = {}
        engine.step([_strip(p) for p in due], emit)
        steps += 1
        if on_step:
            on_step(steps, now_ms())
    return dict(token_ids=tokens, scheduled_arrival_ms=sched, commit_ms=commits, steps=steps,
                trigger_ms=state["trigger"])


def warmup(make):
    """Untimed replay of the two fixed warmup requests on a separate engine."""
    run_replay(make(), [dict(r) for r in WARMUP])


# ---------------------------------------------------------------- metrics (official formulas)

def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    v = sorted(values)
    return v[math.ceil(0.95 * len(v)) - 1]


def trial_metrics(trial: dict, steady_ids: set[str], oracle: dict | None) -> dict:
    """Metrics of one replay. TTFT = first commit - scheduled arrival; makespan = last commit - first arrival;
    with steady_ids also the p95 of each steady stream's largest gap between two commits; with an oracle
    also the share of requests whose tokens all match."""
    sched, commits, toks = trial["scheduled_arrival_ms"], trial["commit_ms"], trial["token_ids"]
    ttft = {k: commits[k][0] - sched[k] for k in commits if commits[k]}
    makespan = max(c[-1] for c in commits.values()) - min(sched.values())
    m = dict(p95_ttft_ms=p95(list(ttft.values())), makespan_ms=makespan, max_ttft_ms=max(ttft.values()))
    if steady_ids:
        gaps = [max(b - a for a, b in zip(commits[k], commits[k][1:])) for k in steady_ids if len(commits[k]) > 1]
        m["p95_worst_gap_ms"] = p95(gaps)
    if oracle is not None:
        m["exact_fraction"] = sum(toks[k] == oracle.get(k) for k in toks) / len(toks)
    if "peak_allocated_mib" in trial:
        m["peak_allocated_mib"] = trial["peak_allocated_mib"]
    return m


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def score_family(base: list[dict], opt: list[dict], pressure: bool) -> dict:
    """Official normalized latency score (0-20) for one trace, plus guard checks. Full score needs a 2x
    better median. The score is 0 if any token differs, or if makespan (or, for Pressure, p95 TTFT) is more
    than 1.25x the baseline's."""
    key = "p95_worst_gap_ms" if pressure else "p95_ttft_ms"
    B = median([m[key] for m in base])
    T = median([m[key] for m in opt])
    exact = all(m.get("exact_fraction", 1.0) == 1.0 for m in opt)
    guard_makespan = median([m["makespan_ms"] for m in opt]) <= 1.25 * median([m["makespan_ms"] for m in base])
    guard_ttft = (not pressure) or median([m["p95_ttft_ms"] for m in opt]) <= 1.25 * median(
        [m["p95_ttft_ms"] for m in base])
    eligible = exact and guard_makespan and guard_ttft
    return dict(metric=key, baseline_median=B, optimized_median=T, ratio=B / max(T, 1e-3), exact=exact,
                guard_makespan=guard_makespan, guard_ttft=guard_ttft,
                score=(20 * min(1.0, B / (2 * max(0.001, T)))) if eligible else 0.0)
