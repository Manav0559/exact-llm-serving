# Round 14: fused kernels, first-hit check + end-to-end A/B (Kaggle T4, 2 Dec 2026, code 427f991)

```
FH {"tag": "first_hit", "executor_env": "fast/fused", "executor": "fast/fused", "selftest": "ok", "exact": true, "worst_excess_ms": 13.3, "worst": {"rid": "r6", "L": 517, "final_chunk": 5, "ttft1": 128.1, "ttft2": 114.8}}
FH {"tag": "first_hit", "executor_env": "fast/nofused", "executor": "fast/nofused", "selftest": "ok", "exact": true, "worst_excess_ms": 10.0, "worst": {"rid": "r14", "L": 600, "final_chunk": 88, "ttft1": 149.8, "ttft2": 139.8}}
```

First-hit: worst first-replay excess 13.3 ms (fused) vs 10.0 ms (unfused): same ordinary first-replay effect, no Triton compile inside a replay (a compile would cost hundreds of ms).

| stress seed 2 trace | family | n | unfused | fused |
|---|---|---|---|---|
| 0 burst 1 11.63 11.35 |  |  |  |  |
| 1 pressure 14 16.89 19.60 |  |  |  |  |
| 2 burst 23 19.02 20.00 |  |  |  |  |
| 3 pressure 23 17.81 19.10 |  |  |  |  |
| 4 burst 6 16.25 17.92 |  |  |  |  |
| 5 pressure 7 16.45 17.97 |  |  |  |  |
| 6 burst 4 16.69 18.90 |  |  |  |  |
| 7 pressure 17 17.88 19.39 |  |  |  |  |
| 8 burst 16 18.75 20.00 |  |  |  |  |
| 9 pressure 23 17.58 18.12 |  |  |  |  |
| **mean** | burst | | **16.47** | **17.64** |
| **mean** | pressure | | **17.32** | **18.84** |

All exact, all guards pass. Decision: fused RMSNorm + RoPE + SiLU*mul ADOPTED (fused.DEFAULT_OPS = ALL_OPS; fallback tier /nofused).
