# Round 17: final-engine check (Kaggle T4, 2 Dec 2026, code 397bbcc)

```
FH {"tag": "first_hit", "executor_env": "", "executor": "fast", "selftest": "ok", "exact": true, "worst_excess_ms": 7.8, "worst": {"rid": "r7", "L": 700, "final_chunk": 60, "ttft1": 157.6, "ttft2": 149.8}}
FH {"tag": "row", "rid": "r0", "L": 1, "final_chunk": 1, "ttft1": 17.2, "ttft2": 17.5}
FH {"tag": "row", "rid": "r1", "L": 70, "final_chunk": 70, "ttft1": 36.1, "ttft2": 36.1}
FH {"tag": "row", "rid": "r2", "L": 99, "final_chunk": 99, "ttft1": 36.1, "ttft2": 35.9}
FH {"tag": "row", "rid": "r3", "L": 150, "final_chunk": 22, "ttft1": 44.8, "ttft2": 44.3}
FH {"tag": "row", "rid": "r4", "L": 201, "final_chunk": 73, "ttft1": 54.7, "ttft2": 52.3}
FH {"tag": "row", "rid": "r5", "L": 333, "final_chunk": 77, "ttft1": 79.4, "ttft2": 75.9}
FH {"tag": "row", "rid": "r6", "L": 517, "final_chunk": 5, "ttft1": 117.4, "ttft2": 114.4}
FH {"tag": "row", "rid": "r7", "L": 700, "final_chunk": 60, "ttft1": 157.6, "ttft2": 149.8}
FH {"tag": "row", "rid": "r8", "L": 37, "final_chunk": 37, "ttft1": 36.0, "ttft2": 35.9}
FH {"tag": "row", "rid": "r9", "L": 127, "final_chunk": 127, "ttft1": 37.4, "ttft2": 36.5}
FH {"tag": "row", "rid": "r10", "L": 255, "final_chunk": 127, "ttft1": 52.7, "ttft2": 52.1}
FH {"tag": "row", "rid": "r11", "L": 413, "final_chunk": 29, "ttft1": 93.1, "ttft2": 92.8}
FH {"tag": "row", "rid": "r12", "L": 766, "final_chunk": 126, "ttft1": 154.6, "ttft2": 150.9}
FH {"tag": "row", "rid": "r13", "L": 3, "final_chunk": 3, "ttft1": 22.2, "ttft2": 17.3}
FH {"tag": "row", "rid": "r14", "L": 600, "final_chunk": 88, "ttft1": 123.4, "ttft2": 121.6}
--- optimized: exact 1.000 | p95 TTFT 112.4 ms | makespan 1685.3 ms | steps 32
counters: {"executor": "fast", "fast_selftest": "ok", "final_logits": "all", "forwards_prefill": 3, "forwards_decode": 92, "prefix_chunks_reused": 1, "full_prompt_hits": 1, "calib_decode_ms": 17.53, "calib_chunk_ms": 25.67}
--- optimized: exact 1.000 | p95 TTFT 1334.9 ms | p95 worst steady gap 120.8 ms | makespan 4276.8 ms | steps 51 | trigger at 161.0 ms
counters: {"executor": "fast", "fast_selftest": "ok", "final_logits": "all", "forwards_prefill": 16, "forwards_decode": 218, "prefix_chunks_reused": 0, "full_prompt_hits": 0, "calib_decode_ms": 17.53, "calib_chunk_ms": 25.67}
```

Selftest ok on the T4 (now covering partial-chunk graph runners); no first-hit cost (worst 7.8 ms); live check exact; decode 17.5 ms, chunk 25.7 ms (calibration). Follow-up: partial graphs restored to M=2..63 (verified exact in r13) because first chunks of 37-99 tokens took ~36 ms on the lean path.

## tc-r18-check (code 36ba9d6, partial graphs M=2..63)
```
FH {"tag": "first_hit", "executor_env": "", "executor": "fast", "selftest": "ok", "exact": true, "worst_excess_ms": 5.6, "worst": {"rid": "r13", "L": 3, "final_chunk": 3, "ttft1": 23.4, "ttft2": 17.8}}
```
Selftest ok, exact, no first-hit cost (worst 5.6 ms); 37-token prompt TTFT 23 ms (36 ms on the lean path in r17).
