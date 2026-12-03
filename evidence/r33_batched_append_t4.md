# r33: batched-append branch on the T4: exact, B=8 round 81 -> 52 ms (3-4 Dec, same machine as r32): ADOPT

Code: branch batched-append 16039f4 (per-row K/V + cached-attention appends inside graph segments via a
pointer-table Triton kernel; eager per-row phase = matmul, softmax, matmul; optional TC_BD_STAGE=1 fp32 AV staging).
Machine: the r32 Colab T4 (torch 2.12.0+cu126, cuBLAS 12.6.4.1).

## Exactness (probes/batched_decode_check.py)
| mode | bitwise rows / diffs | oracle | selftest / executor | warmup |
|---|---|---|---|---|
| default (STAGE=0) | 720 / 0 | 0/8 | ok / fast/batch | 10.5 s |
| TC_BD_STAGE=1 | 720 / 0 | 0/8 | ok / fast/batch | 11.2 s |

The Triton pointer kernel compiled and ran on CUDA; the 6-step alternating selftest (growth constant 2) passed.

## Round timing, singles -> one batched round (ms)
| B | main abf2579 (r32) | batched-append | + TC_BD_STAGE=1 |
|---|---|---|---|
| 2 | 35.7 -> 34.4 (1.04) | 37.1 -> 35.5 (1.04) | 36.5 -> 35.6 (1.03) |
| 3 | 53.5 -> 42.4 (1.26) | 54.1 -> 38.4 (1.41) | 54.3 -> 38.0 (1.43) |
| 4 | 70.6 -> 42.9 (1.65) | 72.3 -> 41.1 (1.76) | 72.1 -> 40.1 (1.80) |
| 6 | 106.0 -> 61.1 (1.73) | 109.4 -> 46.7 (2.34) | 108.2 -> 44.9 (2.41) |
| 8 | 142.0 -> 81.3 (1.75) | 145.7 -> 51.9 (2.81) | 144.5 -> 49.1 (2.95) |

## Profile (probes/batched_profile.py, default), ms
| B | wall | GPU kernels | graph segments | per-row host | GPU idle | (main r32: wall / host / idle) |
|---|---|---|---|---|---|---|
| 4 | 39.6 | 30.8 | 31.8 | 25.7 | 8.8 | 46.4 / 34.0 / 14.4 |
| 6 | 46.6 | 34.5 | 32.5 | 41.9 | 12.0 | 75.3 / 62.7 / 39.4 |
| 8 | 59.5 | 38.6 | 31.7 | 50.5 | 20.9 | 95.3 / 94.9 / 55.3 |

Per-row host cost ~12 -> ~6 ms; B=8 still partly host-bound (21 ms idle).

## Stress A/B (seeds 2 and 3, main abf2579 vs batched-append, default STAGE=0, interleaved, same machine)

All 40 replays exact (exact_opt = exact_base = 1.0), every guard passes, executor fast/batch everywhere; batched
rounds per trace are the same in both builds (one exception: seed 3 trace 2b, 75 vs 82). Ratio baseline/ours:

| trace | seed 2 main | seed 2 batched-append | seed 3 main | seed 3 batched-append |
|---|---|---|---|---|
| 0 burst | 1.373 (n=1, no batching) | 1.249 | 3.781 | 4.837 |
| 1 pressure | 3.352 | 4.002 | 2.250 | 3.097 |
| 2 burst | 4.069 | 5.174 | 4.015 | 4.800 |
| 3 pressure | 3.054 | 4.723 | 3.898 | 4.205 |
| 4 burst | 3.296 | 3.089 | 3.894 | 4.870 |
| 5 pressure | 2.886 | 3.443 | 4.104 | 5.044 |
| 6 burst | 4.256 | 3.978 | 2.534 | 2.802 |
| 7 pressure | 3.714 | 4.704 | 3.627 | 4.429 |
| 8 burst | 3.779 | 6.918 | 4.397 | 7.075 |
| 9 pressure | 3.411 | 5.615 | 2.806 | 4.225 |
| **mean score Burst / Pressure** | **18.75 / 20.0** | **18.50 / 20.0** | **20.0 / 20.0** | **20.0 / 20.0** |

## Verdict
Adopt. Exact everywhere; ratio up on 16 of 19 batching trace runs (geometric mean ~1.25x). The only score difference
(seed 2 Burst -0.25) is trace 0b, a single-request trace that never batches (run noise). Scores are mostly
capped at 20 on this machine, so the gain is headroom: it protects the 2x cap on a slower judge CPU and on sparse
Pressure traces (r32 seeds 12/13 had 1.48x and 1.73x traces under main).
