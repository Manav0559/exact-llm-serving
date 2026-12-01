# Round 15: in-place KV append (Kaggle T4, 2 Dec 2026, code a393249)

```
KB {"tag": "model_level", "prompts": 8, "rows": 2400, "logits_diff": 0, "kv_layers_diff": 0, "oracle_token_mismatch": 0}
KB {"tag": "engine_prefix", "inexact": [], "selftest": "ok", "executor": "fast/kvbuf", "prefix_chunks_reused": 4, "full_hits": 0}
KB {"tag": "timing", "what": "decode_ms", "cat": 20.76, "kvbuf": 20.53, "ratio_median": 0.9889, "ratio_min": 0.9858, "ratio_max": 0.9904, "kvbuf_faster_in": 12}
KB {"tag": "timing", "what": "prefill768_ms", "cat": 188.85, "kvbuf": 188.18, "ratio_median": 0.996, "ratio_min": 0.9908, "ratio_max": 1.0012, "kvbuf_faster_in": 10}
```

Exact (2400 logits rows, all KV layers, tokens = oracle; engine replay with shared prefixes and repeats exact). Decode 1.1% faster (12/12 pairs), prefill 0.4%. Adopted (default on; fallback tier together with cached decode attention: /nodecattn/nokvbuf).
