# r27: Stage 2 order recovery: every decode Linear shape reproduced bit for bit (Colab T4, 3 Dec)

Same T4 session and stack as r26 (torch 2.12.0+cu126, cuBLAS 12.6.4.1), code d2105e4.
`probes/fprev_gemv.py --shape S --hyp H`: FPRev pair probe (full K when K <= 2048, else a 2048-position window),
measured LCAs compared with the structure hypothesis H, then the hypothesis tree validated against F.linear on
random full-K rows, bit for bit after the fp16 cast. Kernel guard passed for every shape (oracle's kernel and grid).

| Linear | kernel | hypothesis | probed | LCA pair diffs | validation rows | mismatches |
|---|---|---|---|---|---|---|
| k_proj (r26) | gemvx grid 64 | gemvx:32 | 1536 (full) | 0 | 999,936 | 0 (post32) |
| q_proj (r26) | gemv2T grid 192 | gemv2T:16:512 | 1536 (full) | 0 | 999,936 | 0 (post32) |
| o_proj | gemv2T grid 192 | gemv2T:16:512 | 1536 (full) | 0 | 999,936 | 0 |
| gate_proj (= up_proj shape) | gemv2T grid 1120 | gemv2T:16:512 | 1536 (full) | 0 | 994,560 | 0 |
| down_proj, K = 8960 | gemvx grid 384 | gemvx:32 (280-term chains) | 2048 window | 0 | 299,520 | 0 |
| lm_head, N = 151,936 | gemvx<true> grid 9496, block 8x16 | gemvx:8 (192-term chains, shfl 4,2,1) | 1536 (full) | 0 | 911,616 | 0 |

o_proj's measured tree is sha-identical to q_proj's (994e0364...). v_proj shares k_proj's shape and up_proj shares
gate_proj's, so the same kernels apply (still covered by the batched kernel check on the real weights).
All bad-output and row-shift checks: 0.

Conclusion: the full decode forward's GEMV summation orders are known for this cuBLAS build: two families,
gemvx:L (L lanes strided by L, sequential chains, shuffle-down tree) and gemv2T:16:512 (segmented chains, sequential
lane sum), bias added after the root in fp32 (post32). Next: the batched Triton kernels (twoclocks/triton_gemv.py)
on the real weights, exactness and speed at B = 1..8.

## Side result: profile of the final engine on Colab (old PROFILE_FINAL, never run before; code a5cb080 = ship engine)

| measurement | wall | GEMM | other kernels | attention | GPU busy | idle inside forward |
|---|---|---|---|---|---|---|
| chunk (128 tok), n = 5 | 22.8 ms | 18.73 | 3.70 | 0 | 22.44 | 0.36 ms |
| final chunk, n = 1 | 28.19 ms | 23.55 | 4.03 | 0 | 27.80 | 0.39 ms |
| decode, n = 60 | 17.69 ms | 14.67 | 1.79 | 0.14 | 16.64 | 1.05 ms |

Whole replays under the profiler: Pressure 8.19 s wall, GPU busy 6.13 s (idle 25.2 %, 48 prefill + 308 decode
forwards); Burst 7.47 s wall, busy 4.99 s (idle 33.2 %, 24 prefill + 276 decode). Replay idle includes waiting
for arrivals (requests arrive over time), so it is not all host overhead. GEMM is ~83 % of a decode: batching
decodes with exact kernels is the remaining lever.
