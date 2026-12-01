# Round 9: cached chunk K/V (Kaggle T4, 2 Dec 2026, code 73b5608)

```
CK {"tag": "model_level", "prompts": 12, "logits_diff": 0, "kv_layers_diff": 0, "oracle_token_mismatch": 0}
CK {"tag": "timing_prefill768", "pairs": 12, "stock_ms": 171.42, "cached_ms": 170.99, "ratio_median": 0.9984, "ratio_min": 0.9912, "ratio_max": 1.003, "cached_faster_in": 8}
CK {"tag": "engine", "selftest": "ok", "executor": "fast", "dec_attn": true, "chunk_kv": true, "calib_decode_ms": 18.79, "calib_chunk_ms": 28.6}
```

Exact (12 prompt lengths: logits and all KV layers identical; tokens = oracle) but the prefill saving is within noise (median ratio 0.998, 8/12 pairs faster). Decision: off by default (adoption needs a measurable gain).
