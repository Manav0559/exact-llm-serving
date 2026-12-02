# Round 21: GPU idle between forwards in real replays (Kaggle T4, 2 Dec 2026, CUDA events, no profiler)

```
IE {"workload": "burst", "trial": 0, "forwards": 300, "span_ms": 5368.2, "busy_ms": 5329.7, "idle_inner_ms": 38.5, "idle_frac": 0.0072, "waits_over_50ms": 0, "median_gap_ms": 0.098, "p90_gap_ms": 0.152}
IE {"workload": "burst", "trial": 1, "forwards": 300, "span_ms": 5355.4, "busy_ms": 5318.9, "idle_inner_ms": 36.5, "idle_frac": 0.0068, "waits_over_50ms": 0, "median_gap_ms": 0.092, "p90_gap_ms": 0.14}
IE {"workload": "burst", "trial": 2, "forwards": 300, "span_ms": 5384.4, "busy_ms": 5344.3, "idle_inner_ms": 40.2, "idle_frac": 0.0075, "waits_over_50ms": 0, "median_gap_ms": 0.105, "p90_gap_ms": 0.156}
IE {"workload": "pressure", "trial": 0, "forwards": 356, "span_ms": 6618.1, "busy_ms": 6565.2, "idle_inner_ms": 52.9, "idle_frac": 0.008, "waits_over_50ms": 0, "median_gap_ms": 0.112, "p90_gap_ms": 0.186}
IE {"workload": "pressure", "trial": 1, "forwards": 356, "span_ms": 6598.3, "busy_ms": 6553.0, "idle_inner_ms": 45.3, "idle_frac": 0.0069, "waits_over_50ms": 0, "median_gap_ms": 0.095, "p90_gap_ms": 0.154}
IE {"workload": "pressure", "trial": 2, "forwards": 356, "span_ms": 6623.3, "busy_ms": 6577.8, "idle_inner_ms": 45.5, "idle_frac": 0.0069, "waits_over_50ms": 0, "median_gap_ms": 0.094, "p90_gap_ms": 0.153}
```

GPU idle between consecutive forwards: 0.68-0.80% of replay time (median ~0.1 ms per boundary). Rule fixed in advance: build host run-ahead only if idle >= ~3%. Not built: the GPU is already kept busy; forwards themselves are the cost.
