"""Virtual-time simulator: the real driver + real engine/policies, with a fake model whose forwards
only advance a virtual clock by a measured cost. Used to design scheduling policies without a GPU.

Scheduling never changes numerics here (every forward keeps the oracle's shape), so exactness is
tested separately (tests/, probes/); this module only answers "which order is faster?".

The default costs (ms) are only placeholders; tools/diag_traces.py passes its own measured costs.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from . import driver


@dataclass
class Costs:
    decode_ms: float = 25.0          # one B=1 decode forward
    decode_per_ctx_ms: float = 0.0   # extra per 1k tokens of context
    chunk_ms: float = 30.0           # one 128-token prefill chunk at context 0
    chunk_per_ctx_ms: float = 4.0    # extra per 1k tokens of context
    step_overhead_ms: float = 0.3    # driver/IPC cost per step() call


class VirtualClock:
    """A clock in seconds that moves only when the fake model or sleep() advances it."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, s)


class FakeCache:
    """KV cache stand-in that only tracks its length n; the engine sets n itself for prefix hits."""

    def __init__(self):
        self.n = 0
        self.layers = []

    def get_seq_length(self):
        return self.n

    def update(self, k, v, i):
        return k, v


class FakeTimedModel:
    """Callable like the Transformers model; advances the virtual clock; logits favour token 1."""

    def __init__(self, clock: VirtualClock, costs: Costs, vocab: int = 8):
        self.clock, self.c, self.vocab = clock, costs, vocab
        self.config = SimpleNamespace(num_hidden_layers=0)

    def __call__(self, input_ids, past_key_values=None, use_cache=True, **kw):
        L = input_ids.shape[1]
        ctx = past_key_values.n if past_key_values is not None else 0
        if L == 1:
            ms = self.c.decode_ms + self.c.decode_per_ctx_ms * ctx / 1000
        else:
            ms = self.c.chunk_ms * L / 128 + self.c.chunk_per_ctx_ms * ctx / 1000
        self.clock.t += ms / 1000
        if past_key_values is not None:
            past_key_values.n += L
        logits = torch.zeros(1, L, self.vocab)
        logits[..., 1] = 1.0
        return SimpleNamespace(logits=logits)


def simulate(make_engine, requests, pressure: bool, costs: Costs):
    """Run one replay in virtual time; returns (record, metrics)."""
    clock = VirtualClock()
    model = FakeTimedModel(clock, costs)
    eng = make_engine(model, clock)
    rec = driver.run_replay(eng, requests, pressure=pressure, clock=clock, sleep=clock.sleep,
                            on_step=lambda *_: clock.sleep(costs.step_overhead_ms / 1000))
    steady = {r["request_id"] for r in requests if r.get("steady")} if pressure else set()
    m = driver.trial_metrics(dict(scheduled_arrival_ms=rec["scheduled_arrival_ms"], commit_ms=rec["commit_ms"],
                                  token_ids=rec["token_ids"]), steady, None)
    return rec, m
