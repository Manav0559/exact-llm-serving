"""Benchmark adapter: make_engine(context, variant) -> object with step(arrivals, emit)."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from twoclocks.variants import make_variant  # noqa: E402


def make_engine(context, variant):
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"variant must be 'optimized' or 'ablation', got {variant!r}")
    return make_variant(context, variant)
