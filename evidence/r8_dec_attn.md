# Round 8: cached decode attention on the T4 + live check (Kaggle T4, 2 Dec 2026)

Probe `probes/dec_attn_check.py` at ffcf0c5:
```
DA {"tag": "op_level", "rows": 3162, "diffs": 0, "first_bad": null, "math_sdpa_available": true}
DA {"tag": "model_level", "prompts": 8, "decode_rows": 1120, "logits_diff": 0, "oracle_token_mismatch": 0}
DA {"tag": "timing", "pairs": 12, "stock_ms": 23.88, "cached_ms": 21.14, "ratio_median": 0.885, "ratio_min": 0.8724, "ratio_max": 0.8896, "cached_faster_in": 12}
DA {"tag": "engine", "selftest": "ok", "executor": "fast", "dec_attn": true, "calib_decode_ms": 20.26}
```

- Op level: 3162 decode-attention calls (S up to 1100, rebuilds, growth) bit-identical to the stock call.
- Model level: 8 prompt lengths x 140 decodes, every logits row identical; tokens equal the oracle.
- Timing: 12 ABBA pairs, cached faster in 12/12; median ratio 0.885 (60 decodes after a 768-token prompt).

Live check `tools/live_check.py --baseline` at 816c2a4 (before cached attention): all exact; burst_mini p95 TTFT 195.7 -> 130.2 ms (1.50x); pressure_mini worst steady gap 215.3 -> 127.6 ms (1.69x). Full table in runs/kaggle-r7-live (local).
