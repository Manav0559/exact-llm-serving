# Round 22: robustness at the envelope limits (Kaggle T4, 2 Dec 2026, code f46281c + probe)

```
EC {"case": "same768x24", "n": 24, "exact_opt": 1.0, "exact_base": 1.0, "ratio": 2.173, "score": 20.0, "guard_makespan": true, "guard_ttft": true, "wall_s": [63.6, 29.7], "peak_mib": 6945, "executor": "fast", "selftest": "ok"}
EC {"case": "ones24", "n": 24, "exact_opt": 1.0, "exact_base": 1.0, "ratio": 2.199, "score": 20.0, "guard_makespan": true, "guard_ttft": true, "wall_s": [59.0, 26.9], "peak_mib": 4659, "executor": "fast", "selftest": "ok"}
EC {"case": "max_mix", "n": 24, "exact_opt": 1.0, "exact_base": 1.0, "ratio": 2.133, "score": 20.0, "guard_makespan": true, "guard_ttft": true, "wall_s": [32.2, 15.7], "peak_mib": 6724, "executor": "fast", "selftest": "ok"}
EC {"case": "nested", "n": 14, "exact_opt": 1.0, "exact_base": 1.0, "ratio": 2.712, "score": 20.0, "guard_makespan": true, "guard_ttft": true, "wall_s": [17.3, 7.9], "peak_mib": 6047, "executor": "fast", "selftest": "ok"}
EC {"case": "pressure_max", "n": 24, "exact_opt": 1.0, "exact_base": 1.0, "ratio": 2.138, "score": 20.0, "guard_makespan": true, "guard_ttft": true, "wall_s": [37.0, 18.6], "peak_mib": 6825, "executor": "fast", "selftest": "ok"}
EC {"case": "late_single", "n": 1, "exact_opt": 1.0, "exact_base": 1.0, "ratio": 1.347, "score": 13.47, "guard_makespan": true, "guard_ttft": true, "wall_s": [7.8, 6.4], "peak_mib": 4733, "executor": "fast", "selftest": "ok"}
TCST_SUMMARY round burst mean_score 20.0 n 5
TCST_SUMMARY round pressure mean_score 19.51 n 5
TCST_SUMMARY round burst mean_score 20.0 n 5
TCST_SUMMARY round pressure mean_score 19.85 n 5
```

- Six adversarial traces (24 identical 768-token prompts; 24 one-token prompts; every awkward length; nested prefixes; 20 simultaneous long prompts in Pressure; one late request): all exact, all guards pass, peak 6.9 GB, longest optimized replay 29.7 s (baseline 63.6 s; 90 s limit).
- Stress seeds 8 and 9 (20 traces): all exact; Burst 20.0 / 20.0, Pressure 19.51 / 19.85 (Colab-like CPU VM).
- Weak spot (structural): a single long-prompt request scores ~1.35x (chunk 25.7 ms vs ~34 ms reference).
- Note: the 'TC_FOLLOW=1' stress run did NOT enable follower mode (stress.py's --policies resets TC_FOLLOW; use --policies round+follow). Re-run as tc-r23-follow.
