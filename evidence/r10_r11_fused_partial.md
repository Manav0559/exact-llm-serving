# Rounds 10-11: fused kernels and partial-chunk graphs (Kaggle T4, 2 Dec 2026)

## Fused kernels (probes/fused_check.py, code 40bc6b5)
```
FZ {"tag": "versions", "torch": "2.12.0+cu126", "triton": "3.7.0"}
FZ {"tag": "rsqrt_all_positive_floats", "total": 2139095042, "diffs": 8388607}
FZ {"tag": "silu_mul", "g_values": 63488, "u_values": 1024, "diffs": 0}
FZ {"tag": "rope", "elements": 2994432, "diffs": 14}
FZ {"tag": "rms", "rows": 40000, "diffs": 0}
FZ {"tag": "model_level", "prompts": 8, "final_logits_diff": 0, "decode_rows": 1120, "decode_logits_diff": 0, "kv_layers_diff": 0, "oracle_token_mismatch": 0, "fused_active": true}
FZ {"tag": "timing", "what": "decode_ms", "pairs": 12, "unfused": 20.43, "fused": 18.96, "ratio_median": 0.929, "ratio_min": 0.9254, "ratio_max": 0.9314, "fused_faster_in": 12}
FZ {"tag": "timing", "what": "prefill768_ms", "pairs": 12, "unfused": 183.35, "fused": 163.45, "ratio_median": 0.8915, "ratio_min": 0.8852, "ratio_max": 0.8984, "fused_faster_in": 12}
```

- rsqrt: 8,388,607 diffs = exactly the number of positive subnormal floats (Triton flushes subnormal inputs); RMSNorm feeds rsqrt var+eps >= 1e-6, so this range never occurs. Diagnostic tc-r12-fdiag confirms the range.
- RoPE: 14 diffs in 3.0M elements (batches drawn from all fp16 values): fused RoPE NOT trusted until explained (diagnostic tc-r12-fdiag).
- SiLU*mul and RMSNorm: 0 diffs; model level 0 diffs (logits, KV, tokens = oracle).
- Speed: decode 20.43 -> 18.96 ms (12/12), 768-token prefill 183.4 -> 163.5 ms (12/12).

## Partial-chunk graphs (probes/partial_chunk_sweep.py, code 67c5ea2)
```
PC {"tag": "sweep", "M": 2, "past": 0, "lean_ms": 31.19, "graph_ms": 18.63, "identical": true, "capture_s": 0.55, "mem_mib": 17.4}
PC {"tag": "sweep", "M": 2, "past": 256, "lean_ms": 25.55, "graph_ms": 19.51, "identical": true, "capture_s": 0.55, "mem_mib": 17.4}
PC {"tag": "sweep", "M": 4, "past": 0, "lean_ms": 30.79, "graph_ms": 18.57, "identical": true, "capture_s": 0.06, "mem_mib": 18.5}
PC {"tag": "sweep", "M": 4, "past": 256, "lean_ms": 25.56, "graph_ms": 19.44, "identical": true, "capture_s": 0.06, "mem_mib": 18.5}
PC {"tag": "sweep", "M": 8, "past": 0, "lean_ms": 31.26, "graph_ms": 18.98, "identical": true, "capture_s": 0.06, "mem_mib": 20.8}
PC {"tag": "sweep", "M": 8, "past": 256, "lean_ms": 25.12, "graph_ms": 19.67, "identical": true, "capture_s": 0.06, "mem_mib": 20.8}
PC {"tag": "sweep", "M": 16, "past": 0, "lean_ms": 31.37, "graph_ms": 20.98, "identical": true, "capture_s": 0.07, "mem_mib": 25.3}
PC {"tag": "sweep", "M": 16, "past": 256, "lean_ms": 25.53, "graph_ms": 21.59, "identical": true, "capture_s": 0.07, "mem_mib": 25.3}
PC {"tag": "sweep", "M": 24, "past": 0, "lean_ms": 32.24, "graph_ms": 23.62, "identical": true, "capture_s": 0.07, "mem_mib": 29.8}
PC {"tag": "sweep", "M": 24, "past": 256, "lean_ms": 26.3, "graph_ms": 23.84, "identical": true, "capture_s": 0.07, "mem_mib": 29.8}
PC {"tag": "sweep", "M": 32, "past": 0, "lean_ms": 32.17, "graph_ms": 24.15, "identical": true, "capture_s": 0.07, "mem_mib": 34.3}
PC {"tag": "sweep", "M": 32, "past": 256, "lean_ms": 25.97, "graph_ms": 24.44, "identical": true, "capture_s": 0.07, "mem_mib": 34.3}
PC {"tag": "sweep", "M": 48, "past": 0, "lean_ms": 32.2, "graph_ms": 24.98, "identical": true, "capture_s": 0.08, "mem_mib": 43.4}
PC {"tag": "sweep", "M": 48, "past": 256, "lean_ms": 26.34, "graph_ms": 25.18, "identical": true, "capture_s": 0.08, "mem_mib": 43.4}
PC {"tag": "sweep", "M": 64, "past": 0, "lean_ms": 32.48, "graph_ms": 26.08, "identical": true, "capture_s": 0.08, "mem_mib": 52.4}
PC {"tag": "sweep", "M": 64, "past": 256, "lean_ms": 27.07, "graph_ms": 26.06, "identical": true, "capture_s": 0.08, "mem_mib": 52.4}
PC {"tag": "sweep", "M": 96, "past": 0, "lean_ms": 32.89, "graph_ms": 29.56, "identical": true, "capture_s": 0.08, "mem_mib": 70.6}
PC {"tag": "sweep", "M": 96, "past": 256, "lean_ms": 28.63, "graph_ms": 28.41, "identical": true, "capture_s": 0.08, "mem_mib": 70.6}
PC {"tag": "sweep", "M": 127, "past": 0, "lean_ms": 33.4, "graph_ms": 32.06, "identical": true, "capture_s": 0.09, "mem_mib": 87.9}
PC {"tag": "sweep", "M": 127, "past": 256, "lean_ms": 30.62, "graph_ms": 30.66, "identical": true, "capture_s": 0.09, "mem_mib": 87.9}
```

Graph runner per exact length M is bit-identical at every M tested; saves 7-12 ms for a first chunk of M<=64 and 1-6 ms after past; capture ~0.07 s and 17-52 MiB per runner. Implemented for M=2..63 (commit 120cb29); verification + A/B job tc-r13-partial-ab.

## Diagnostic tc-r12-fdiag (code 4973217)

- rsqrt: all 8,388,607 mismatches are subnormal inputs (bits 0x1..0x7fffff); every normal input matches.
  RMSNorm feeds rsqrt var+eps >= 1e-6 (normal), so the fused RMSNorm is exact on its whole domain.
- RoPE: 0 value mismatches when the same 40 batches are replayed. The 14 "diffs" in fused_check were the
  probe's stride check on the 14 batches with L=1 (size-1 dimension strides differ; no value differs).
  The model-level test (0 logits diffs, prompts of length 1 and decodes included) covers that layout.
- Conclusion: all three fused ops are value-exact on the model's domain. Before enabling by default:
  first-hit (Triton specialization) check and an end-to-end A/B.
