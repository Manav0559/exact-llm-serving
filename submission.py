"""Benchmark adapter: make_engine(context, variant) -> object with step(arrivals, emit).

All the logic lives in the twoclocks package; twoclocks/variants.py builds the engine.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from twoclocks.variants import make_variant  # noqa: E402


def make_engine(context, variant):
    """Return a fresh engine for one replay: empty queue, empty KV caches, empty prefix store.

    context: needs .target (the loaded FP16 model), .device and .max_active.
    variant: "optimized" or "ablation" (the same engine with one mechanism replaced).
    The first call in a process is slow: it captures the CUDA graphs and runs the warmup self-test. Later
    calls reuse those and only create new request state."""
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"variant must be 'optimized' or 'ablation', got {variant!r}")
    return make_variant(context, variant)
