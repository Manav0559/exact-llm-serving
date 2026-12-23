"""Alternative scheduling policies, kept for experiments. The shipped engine does not use them: `optimized` runs
the reference round order (engine.BaselinePolicy), because each policy here improved Burst time to first token
only by making the Pressure gaps worse, or gave no clear gain (evidence/r20_sched_sim.md).
make_variant can select DeadlinePolicy and RoundPlusPolicy (TC_POLICY); tools/diag_traces.py runs the others.

Every action is one oracle-shaped forward (one 128-chunk or one decode for one request), so a policy only
changes the ORDER of work, never the numerics. A policy has two methods: pick_admit(queue, eng) chooses the
next request to admit, and run_step(eng, emit) runs the forwards of one engine step. The contract allows at
most 8 commits per request in one step.

DeadlinePolicy
  Each decoding stream r has a gap deadline  d_r = last_commit_r + G.
  Repeatedly, until the step's time slice is used:
    1. If some request is waiting for its first token, run the next prefill chunk of the oldest such
       request, provided every decoding stream can still be served before its deadline afterwards
       (EDF feasibility check with estimated costs). Oldest-first minimises the maximum TTFT
       (Jackson's EDD rule).
    2. Else, if requests are queued behind the 8-active cap, decode the stream with the fewest tokens
       left (it frees a slot soonest), provided the EDF check still holds.
    3. Else decode the stream with the earliest deadline (round-robin by age).
  G is the single knob trading Burst TTFT against Pressure gaps. It never drops below one "round"
  (all decodes + one chunk), so prefill always makes progress, like the reference.
"""
from __future__ import annotations


class DeadlinePolicy:
    """Prefill first, as long as every decoding stream can still meet its gap deadline (rules in the module
    docstring). Costs are the measured decode_ms and chunk_ms; slice_ms limits one run_step."""

    name = "deadline"

    def __init__(self, gap_ms: float = 120.0, slice_ms: float = 40.0, decode_ms: float = 12.0,
                 chunk_ms: float = 25.0, gap_rounds: float | None = None):
        self.G, self.slice = gap_ms, slice_ms
        self.k = gap_rounds          # if set: G = k x (one decode per stream + one chunk), load-relative
        self.td, self.tc = decode_ms, chunk_ms

    def pick_admit(self, queue, eng):
        return min(queue, key=lambda r: r.seq)          # FIFO by arrival

    def _feasible(self, now, first_cost, decoders, G):
        """After work of first_cost ms, can every decoder still get one decode, oldest commit first, within G
        ms of its last commit? (EDF = earliest deadline first.)"""
        t = now + first_cost
        for r in sorted(decoders, key=lambda r: r.last_commit):
            t += self.td
            if t > r.last_commit + G:
                return False
        return True

    def next_action(self, eng):
        now = eng.clock()
        decoders = [r for r in eng.active if r.decoding and r.out]
        waiting_first = [r for r in eng.active if r.prefilling]
        if not decoders and not waiting_first:
            return None
        round_ms = len(decoders) * self.td + self.tc
        G = self.k * round_ms if self.k is not None else max(self.G, round_ms)
        G = max(G, round_ms)
        if waiting_first:
            oldest = min(waiting_first, key=lambda r: r.seq)
            if not decoders or self._feasible(now, self.tc, decoders, G):
                return ("P", oldest)
        if not decoders:
            return ("P", min(waiting_first, key=lambda r: r.seq))
        if eng.queue:
            short = min(decoders, key=lambda r: (r.n_out - len(r.out), r.seq))
            rest = [r for r in decoders if r is not short]
            if self._feasible(now, self.td, rest, G):
                return ("D", short)
        return ("D", min(decoders, key=lambda r: (r.last_commit, r.seq)))

    def run_step(self, eng, emit):
        start = eng.clock()
        while True:
            act = self.next_action(eng)
            if act is None:
                return
            kind, r = act
            if kind == "P":
                eng.prefill_chunk(r, emit)
            else:
                eng.decode(r, emit)
            if r.finished:
                eng.active = [x for x in eng.active if not x.finished]
                if eng.queue:          # a slot opened: return so admission (and new arrivals) happen
                    return
            if eng.clock() - start >= self.slice or max(eng.step_commits.values(), default=0) >= 8:
                return


class RoundPlusPolicy:
    """Reference round order (every decoding stream once, in admission order, then one prefill chunk for
    the oldest request in prefill), plus `extra` additional decodes per round for the stream with the
    fewest tokens left while requests are queued behind the 8-active cap, so a slot frees sooner."""

    name = "roundplus"

    def __init__(self, extra: int = 1):
        self.extra = extra

    def pick_admit(self, queue, eng):
        return min(queue, key=lambda r: r.seq)

    def run_step(self, eng, emit):
        for r in list(eng.active):
            if r.decoding and r.out:
                eng.decode(r, emit)
        if eng.queue and self.extra:
            dec = [r for r in eng.active if r.decoding and r.out]
            if dec:
                short = min(dec, key=lambda r: (r.n_out - len(r.out), r.seq))
                for _ in range(self.extra):
                    if short.decoding and eng.step_commits.get(short.rid, 0) < 8:
                        eng.decode(short, emit)
        for r in eng.active:
            if r.prefilling:
                eng.prefill_chunk(r, emit)
                break


class SlackMaxPolicy:
    """Prefill priority bounded by the largest inter-token gap this replay has already produced.

    A stream's worst-gap metric only sees its single largest gap, so any round shorter than the
    largest gap the engine has already caused costs nothing on that metric. Budget
        G = max(own_round, margin * max(M, floor_frac * baseline_round, floor_ms))
    where M is the running maximum of observed decoder gaps in this replay (ratchet, never decreases),
    own_round = one decode per decoding stream (+ one chunk if any prefill is pending) at calibrated
    costs, baseline_round the same at the reference path's costs. Then, like DeadlinePolicy: run the
    oldest request's next prefill chunk whenever every decoding stream can still be served before
    last_commit + G afterwards (EDF check); G never drops below one round, so prefill always progresses;
    otherwise decode the stream that waited longest.
    Uses only observed engine state; total work is unchanged (work-conserving), so makespan is too.
    """

    name = "slackmax"

    def __init__(self, decode_ms: float = 20.0, chunk_ms: float = 28.0, base_decode_ms: float = 37.0,
                 base_chunk_ms: float = 40.0, floor_frac: float = 0.0, floor_ms: float = 0.0,
                 margin: float = 0.95, slice_ms: float = 40.0, ratchet: str = "load"):
        self.td, self.tc = decode_ms, chunk_ms
        self.btd, self.btc = base_decode_ms, base_chunk_ms
        self.floor_frac, self.floor_ms, self.margin, self.slice = floor_frac, floor_ms, margin, slice_ms
        self.M = 0.0
        self.ratchet = ratchet        # "load": M = peak predicted round; "gap": M = peak observed gap
        self.last_chunk_t = float("-inf")

    def pick_admit(self, queue, eng):
        return min(queue, key=lambda r: r.seq)

    def budget(self, n_dec, prefill_pending):
        own = n_dec * self.td + (self.tc if prefill_pending else 0.0)
        base = n_dec * self.btd + (self.btc if prefill_pending else 0.0)
        return max(own, self.margin * max(self.M, self.floor_frac * base, self.floor_ms))

    def _feasible(self, now, first_cost, decoders, G):
        t = now + first_cost
        for r in sorted(decoders, key=lambda r: r.last_commit):
            t += self.td
            if t > r.last_commit + G:
                return False
        return True

    def next_action(self, eng):
        now = eng.clock()
        decoders = [r for r in eng.active if r.decoding and r.out]
        waiting = [r for r in eng.active if r.prefilling]
        if not decoders and not waiting:
            return None
        if waiting:
            oldest = min(waiting, key=lambda r: r.seq)
            if not decoders:
                return ("P", oldest)
            if self.ratchet == "load":
                self.M = max(self.M, len(decoders) * self.td + self.tc)
            if all(r.last_commit >= self.last_chunk_t for r in decoders):
                return ("P", oldest)          # every stream served since the last chunk: the reference round
            G = self.budget(len(decoders), True)
            if self._feasible(now, self.tc, decoders, G):
                return ("P", oldest)          # extra chunk inside the slack
        return ("D", min(decoders, key=lambda r: (r.last_commit, r.seq)))

    def run_step(self, eng, emit):
        start = eng.clock()
        while True:
            act = self.next_action(eng)
            if act is None:
                return
            kind, r = act
            if kind == "P":
                eng.prefill_chunk(r, emit)
                self.last_chunk_t = eng.clock()
            else:
                prev = r.last_commit
                eng.decode(r, emit)
                if prev is not None and self.ratchet == "gap":
                    self.M = max(self.M, r.last_commit - prev)
            if r.finished:
                eng.active = [x for x in eng.active if not x.finished]
                if eng.queue:
                    return
            if eng.clock() - start >= self.slice or max(eng.step_commits.values(), default=0) >= 8:
                return


class RoundSlackPolicy:
    """The reference round (every decoding stream once in admission order, then one prefill chunk for
    the oldest request in prefill), plus extra chunks inside the slack below the peak round.

    M = the longest round this replay has needed so far, predicted from load (decoders x decode cost +
    one chunk); it only grows. After the round's chunk, run another chunk for the oldest request still
    in prefill while every decoding stream's projected next commit (now + chunk + its position in the
    next round x decode cost) stays within margin x M of its last commit. The worst-gap metric sees only
    a stream's largest gap, so gaps below the peak round cost nothing there, and finishing prefill
    sooner lowers time to first token. margin=0 gives exactly the reference round.
    Decode cost = max(calibrated, the engine's running average), so it tracks context length.
    """

    name = "roundslack"

    def __init__(self, decode_ms: float = 20.0, chunk_ms: float = 28.0, margin: float = 0.95,
                 max_extra: int = 6):
        self.td, self.tc, self.margin, self.max_extra = decode_ms, chunk_ms, margin, max_extra
        self.M = 0.0

    def pick_admit(self, queue, eng):
        return queue[0]

    def _costs(self, eng):
        td = max(self.td, eng.counters.get("ema_decode_ms", 0.0))
        tc = max(self.tc, eng.counters.get("ema_chunk_ms", 0.0))
        return td, tc

    def run_step(self, eng, emit):
        td, tc = self._costs(eng)
        decoders = [r for r in eng.active if r.decoding and r.out]
        prefill_pending = any(r.prefilling for r in eng.active)
        self.M = max(self.M, len(decoders) * td + (tc if prefill_pending else 0.0))
        for r in list(eng.active):
            if r.decoding and r.out:
                eng.decode(r, emit)
        ran = False
        for r in eng.active:
            if r.prefilling:
                eng.prefill_chunk(r, emit)
                ran = True
                break
        if not ran or self.margin <= 0:
            return
        for _ in range(self.max_extra):
            waiting = [r for r in eng.active if r.prefilling]
            if not waiting:
                return
            td, tc = self._costs(eng)
            now = eng.clock()
            decs = [r for r in eng.active if r.decoding and r.out]
            if any(now + tc + (i + 1) * td - r.last_commit > self.margin * self.M for i, r in enumerate(decs)):
                return
            eng.prefill_chunk(waiting[0], emit)


class IncumbentPolicy:
    """Reference round with deferral of "same-cohort" decoders while prefill is pending.

    A decoder d is deferrable if some request still in prefill arrived no earlier than
    d.arrived_at - hold_ms (d is not an incumbent relative to that prefill). Each step: decode every
    non-deferrable decoder, plus every deferrable one whose wait since its last commit would otherwise
    exceed budget x (the reference round length now: decoders x decode cost + one chunk); then one
    chunk for the oldest prefilling request. So no stream waits much longer than under the reference
    round, and prefill gets the time the deferred decodes would have used. Same forwards, same shapes;
    never idles while work exists. hold_ms=None = reference round."""

    name = "incumbent"

    def __init__(self, hold_ms: float | None = 0.0, budget: float = 1.0, decode_ms: float = 20.0,
                 chunk_ms: float = 28.0):
        self.hold, self.budget, self.td, self.tc = hold_ms, budget, decode_ms, chunk_ms

    def pick_admit(self, queue, eng):
        return queue[0]

    def run_step(self, eng, emit):
        td = max(self.td, eng.counters.get("ema_decode_ms", 0.0))
        tc = max(self.tc, eng.counters.get("ema_chunk_ms", 0.0))
        pref = [r for r in eng.active if r.prefilling]
        decs = [r for r in eng.active if r.decoding and r.out]
        round_ms = len(decs) * td + (tc if pref else 0.0)
        now = eng.clock()
        for i, r in enumerate(decs):
            deferrable = self.hold is not None and any(p.arrived_at >= r.arrived_at - self.hold for p in pref)
            # projected commit time if deferred one more step: wait for remaining decodes + chunk + this one
            if deferrable and (now + tc + td * (i + 1) - (r.last_commit or now)) < self.budget * round_ms:
                continue
            eng.decode(r, emit)
            now = eng.clock()
        if pref:
            eng.prefill_chunk(pref[0], emit)
