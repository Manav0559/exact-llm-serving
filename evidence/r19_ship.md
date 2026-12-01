# Round 19: ship verification on the final commit (Kaggle T4, 2 Dec 2026, code 4348980)

```
PV {"tag": "build", "without_s": 4.05, "partial_extra_s": 4.9, "base_mib": 98, "partial_extra_mib": 1380, "runners": 62}
PV {"tag": "bitwise", "cases": 124, "logits_diff": 0, "kv_diff": 0, "oracle_checked": 124, "oracle_mismatch": 0}
PV {"tag": "engine", "selftest": "ok", "executor": "fast", "partial_runners": 62, "peak_mib": 4929}
burst judge_style_optimized {"metric": "p95_ttft_ms", "baseline_median": 7315.499720999933, "optimized_median": 3825.385795999987, "ratio": 1.9123560631843675, "exact": true, "guard_makespan": true, "guard_ttft": true, "score": 19.123560631843674}
pressure judge_style_optimized {"metric": "p95_worst_gap_ms", "baseline_median": 296.7626479999126, "optimized_median": 163.6969709998084, "ratio": 1.8128780648009666, "exact": true, "guard_makespan": true, "guard_ttft": true, "score": 18.128780648009666}
TCST_SUMMARY round burst mean_score 19.75 n 5
TCST_SUMMARY round pressure mean_score 18.38 n 5
TCST_SUMMARY round burst mean_score 18.91 n 5
TCST_SUMMARY round pressure mean_score 18.71 n 5
```

- Partial-chunk graphs: 124 cases (M=2..63, first chunk and after past), 0 logits/KV diffs, 124/124 tokens = oracle.
- Practice (3 trials): all exact; Burst 1.91x (19.1), Pressure 1.81x (18.1); baseline Burst median 7315 ms (machine between the fast-CPU and Colab-like VMs seen before).
- Stress seeds 5 and 6 (20 new traces): all exact, all guards pass, selftest ok; Burst 19.75 / 18.91, Pressure 18.38 / 18.71.

Engine frozen at this commit (tag final-2dec).
