# Round 13: partial-chunk graphs, verification + end-to-end A/B (Kaggle T4, 2 Dec 2026, code 120cb29)

```
PV {"tag": "build", "without_s": 0.62, "partial_extra_s": 4.91, "base_mib": 98, "partial_extra_mib": 1380, "runners": 62}
PV {"tag": "bitwise", "cases": 124, "logits_diff": 0, "kv_diff": 0, "oracle_checked": 14, "oracle_mismatch": 0}
PV {"tag": "engine", "selftest": "ok", "executor": "fast", "partial_runners": 62, "peak_mib": 4899}
```

| stress seed 2 | without partial graphs | with (M=2..63) |
|---|---|---|
| Burst mean | 16.02 | 15.78 |
| Pressure mean | 16.79 | 16.66 |

All exact, all guards pass. Difference within run-to-run noise (single traces move up to +-2 points between identical configurations, e.g. trace 1: 18.23 vs 15.82). Micro gain is real (first chunk M<=32: ~31 -> ~19 ms) but few requests' TTFT is a short first chunk.

Decision: keep graphs only for M=2..31 (largest per-request gain, ~half the memory/warmup); expected end-to-end effect neutral, upside on short-prompt-only traces.
