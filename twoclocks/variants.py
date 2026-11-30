"""Variant factory.

baseline  : the published reference engine (FIFO, reference round order, Transformers forward).
optimized : DeadlinePolicy + exact prefix reuse + fast executor (lean forward, CUDA-graph decode).
ablation  : optimized with ONE mechanism replaced. Default: scheduler -> reference round order.
            TC_ABLATE=prefix | executor | scheduler selects which (for extra analysis runs).
Tunables (env, for experiments): TC_GAP_MS (deadline G), TC_SLICE_MS.
"""
from __future__ import annotations

import os
import time

from .engine import BaselinePolicy, Engine
from .policies import DeadlinePolicy


def _is_qwen(model) -> bool:
    return hasattr(model, "model") and hasattr(model.model, "layers") and hasattr(model, "lm_head")


def make_variant(context, variant: str):
    model, device, max_active = context.target, context.device, int(context.max_active)
    t0 = time.perf_counter()
    clock = lambda: (time.perf_counter() - t0) * 1e3  # noqa: E731
    if variant == "baseline":
        return Engine(model, device, max_active, BaselinePolicy(), prefix_cache=False, clock=clock)
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"unknown variant {variant!r}")
    ablate = os.environ.get("TC_ABLATE", "scheduler") if variant == "ablation" else None
    policy = DeadlinePolicy(gap_ms=float(os.environ.get("TC_GAP_MS", 100)),
                            slice_ms=float(os.environ.get("TC_SLICE_MS", 40)))
    if ablate == "scheduler":
        policy = BaselinePolicy()
    executor = "fast" if _is_qwen(model) and ablate != "executor" else "solo"
    return Engine(model, device, max_active, policy, prefix_cache=(ablate != "prefix"), clock=clock,
                  executor=executor)
