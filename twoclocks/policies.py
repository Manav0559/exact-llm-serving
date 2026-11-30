"""Scheduling policies. Every action is one oracle-shaped forward (one 128-chunk or one decode for one
request), so a policy only changes the ORDER of work, never the numerics.

DeadlinePolicy (the optimized scheduler)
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
    name = "deadline"

    def __init__(self, gap_ms: float = 120.0, slice_ms: float = 40.0, decode_ms: float = 12.0,
                 chunk_ms: float = 25.0):
        self.G, self.slice = gap_ms, slice_ms
        self.td, self.tc = decode_ms, chunk_ms

    def pick_admit(self, queue, eng):
        return min(queue, key=lambda r: r.seq)          # FIFO by arrival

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
        waiting_first = [r for r in eng.active if r.prefilling]
        if not decoders and not waiting_first:
            return None
        G = max(self.G, len(decoders) * self.td + self.tc)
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
