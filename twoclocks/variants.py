"""Variant factory: baseline (the published reference), optimized, ablation."""
from __future__ import annotations

import time

from .engine import BaselinePolicy, Engine


class RoundPolicy(BaselinePolicy):
    """Placeholder optimized policy (v0): baseline round structure; mechanisms are added on top."""

    name = "round"


def make_variant(context, variant: str):
    model, device, max_active = context.target, context.device, int(context.max_active)
    t0 = time.perf_counter()
    clock = lambda: (time.perf_counter() - t0) * 1e3  # noqa: E731
    if variant == "baseline":
        return Engine(model, device, max_active, BaselinePolicy(), prefix_cache=False, clock=clock)
    if variant == "optimized":
        return Engine(model, device, max_active, RoundPolicy(), prefix_cache=True, clock=clock)
    if variant == "ablation":      # same engine, prefix reuse disabled
        return Engine(model, device, max_active, RoundPolicy(), prefix_cache=False, clock=clock)
    raise ValueError(f"unknown variant {variant!r}")
