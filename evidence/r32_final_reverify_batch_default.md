# r32: final T4 re-verify of the default engine with exact batched decode on (3 Dec, new Colab account): PASS

Code: aa4ef55 = main abf2579 (TC_BATCH=3 default, fallback tiers with/without batching) + first_hit knobs.
**No environment variables**: everything below runs the judged defaults.
Machine: fresh Colab, Tesla T4, Intel Xeon @ 2.00GHz x 2 vCPU, torch 2.12.0+cu126, transformers 5.15.1,
cuBLAS 12.6.4.1 (same cuBLAS build the summation orders were recovered on, r26-r27).

## Exactness and default path
- batched_decode_check: 720 rows, 0 logits differences; oracle 0/8 mismatches; engine selftest ok,
  executor **fast/batch** (default), threshold 3, warmup 9.1 s.
- first_hit (400 ms gaps, 3 tokens): fast/batch, selftest ok, exact; worst first-replay excess 4.6 ms.
- first_hit dense (FH_GAP_MS=0, FH_OUT=40; 15 requests at t=0): exact, **90 batched rounds / 575 batched rows**.
  TTFT differences between the two replays are queueing variance (-558 to +68 ms, the second replay slower on the
  queued requests), not a first-hit cost.

## Round timing (singles via graphs -> one batched round, ms)
B2 35.7 -> 34.4 (1.04x) | B3 53.5 -> 42.4 (1.26x) | B4 70.6 -> 42.9 (1.65x) | B6 106.0 -> 61.1 (1.73x) | B8 142.0 -> 81.3 (1.75x)

## Profile of a batched round (probes/batched_profile.py)

| B | wall ms | GPU kernels ms | graph segments GPU ms | per-row phase host ms | GPU idle ms |
|---|---|---|---|---|---|
| 4 | 46.4 | 32.0 | 29.2 | 34.0 | 14.4 |
| 6 | 75.3 | 35.9 | 28.2 | 62.7 | 39.4 |
| 8 | 95.3 | 40.1 | 29.2 | 94.9 | 55.3 |

Host-bound: GPU time is nearly flat in B (batched GEMVs: _gemv2t ~15.5-16 ms, _gemvx ~8.1 ms per round), while the
eager per-row KV-append/attention phase costs ~12 ms of host time per row. Next lever: one kernel per layer for all
rows' cache appends (pure copies, exact), fewer per-row launches.

## Practice (tools/practice.py, 3 trials, defaults) -> results/practice.json on the Colab machine

| workload | baseline (3 trials) | optimized | ablation | baseline/optimized (means of the trials) |
|---|---|---|---|---|
| Burst p95 TTFT (ms) | 8609.8 / 8263.2 / 8794.5 | 2552.9 / 2401.4 / 2395.8 | 7543.8 / 7946.3 / 7989.7 | ~3.5x |
| Pressure p95 worst gap (ms) | 433.6 / 448.7 / 345.1 | 152.7 / 110.3 / 116.4 | 458.6 / 417.3 / (3rd) | ~3.2x |
| makespan Burst (ms) | ~12,000 | ~3,700-3,900 | ~11,800 | |

Every replay exact_fraction 1.0. (Before batching, practice was ~1.9-2.1x Burst / ~1.8-2.4x Pressure.)
The official results/practice.json still comes from the user's own Colab run of OFFICIAL_RUN.ipynb.

## Stress seeds 12 and 13 (10 traces each, defaults): 20/20 exact, every guard passes

| trace | seed 12: score / ratio (batched rounds/rows) | seed 13 |
|---|---|---|
| 0 burst | 20 / 3.659 (90/552) | 19.37 / 1.937 (54/286) |
| 1 pressure | 20 / 3.506 (58/290) | 14.75 / 1.475 (40/209) |
| 2 burst | 20 / 2.017 (23/71) | 20 / 3.479 (92/632) |
| 3 pressure | 20 / 2.396 (84/537) | 20 / 2.632 (48/240) |
| 4 burst | 20 / 7.740 (93/577) | 20 / 3.530 (55/328) |
| 5 pressure | 20 / 3.440 (56/374) | 20 / 3.942 (84/549) |
| 6 burst | 20 / 3.886 (57/315) | 20 / 3.674 (84/558) |
| 7 pressure | 20 / 3.927 (108/643) | 20 / 3.041 (46/234) |
| 8 burst | 20 / 6.493 (60/361) | 20 / 3.668 (62/356) |
| 9 pressure | 17.26 / 1.726 (38/207) | 20 / 4.108 (112/763) |
| **mean burst / pressure** | **20.0 / 19.45** | **19.87 / 18.95** |

Executor fast/batch with selftest ok on every trace; batched rounds on every trace (23-112). No baseline-off
run on these seeds (this is a verification of the default, not an A/B; the A/B is r31). The two sub-cap traces
(12/9p 1.73x, 13/1p 1.48x) are Pressure traces with few concurrent decoders; earlier non-batched seeds show the
same occasional sub-2x Pressure traces (seed 3 off: 1.55x, 1.86x), so they are not a batching regression.

## Verdict
The batch-on default (main abf2579) is verified on a fresh T4: exact everywhere (bitwise check, oracle, first_hit
sparse+dense, practice 3x3, 20 stress traces), default executor fast/batch, all guards pass. Ready to re-tag.
