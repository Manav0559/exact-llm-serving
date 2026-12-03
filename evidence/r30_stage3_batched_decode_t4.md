# r30: Stage 3 batched decode in the engine on the T4: exact, but the round is slower than graph singles (3 Dec)

Code: main d1cb8e1 (twoclocks/batched_decode.py; engine TC_BATCH=T, off by default; /nobatch fallback tier).
Probe: `probes/batched_decode_check.py`, then `TC_BATCH=3 probes/first_hit.py`. Colab T4, same session as r26-r29.

## Exactness
- Bitwise: B = 2, 3, 5, 8 x 40 steps vs single graph decodes: 720 rows, **0 logits differences**; oracle tokens
  checked on 8 requests: 0 mismatches.
- Engine selftest with TC_BATCH=3: ok (executor fast/batch, batched tier active), warmup 9.1 s.
- first_hit with TC_BATCH=3: clean run, no errors (requests 400 ms apart, so the trace likely never had 3 decoders).

## Timing: one batched round vs B single decodes (synchronized wall, ms)

| B | B singles (CUDA graphs) | one batched round | ratio |
|---|---|---|---|
| 2 | 35.28 | 86.38 | 0.41 |
| 3 | 52.23 | 78.66 | 0.66 |
| 4 | 70.41 | 94.26 | 0.75 |
| 6 | 107.14 | 127.08 | 0.84 |
| 8 | 144.40 | 160.66 | 0.90 |

## Reading / decision
- Not adopted (stress A/B not run: the round itself is slower at every B, so the adoption rule cannot pass).
- Batched GEMVs account for only ~67 ms of the B = 8 round (r28/r29: ~58 ms layers + 9 ms lm_head); the rest is the
  eager per-row work (RMSNorm, KV append, attention, x B x 28 layers) plus Triton launches, whereas the singles run
  inside CUDA graphs. The B = 2 round costing more than B = 3 also suggests first-call effects in the timing.
- Next: CUDA-graph the batched round per B; batch RMSNorm over [B, 1536] (row-wise kernel, bitwise test) and the
  KV append + attention as one launch; tuned GEMV configs (sweep: q_proj best bn 8 / warps 4 / unroll 4 = 0.126 ms
  vs ~0.16-0.19 default, all 50 tried configs exact).
