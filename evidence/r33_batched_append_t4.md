# r33: batched-append branch on the T4: exact, B=8 round 81 -> 52 ms (3 Dec, same machine as r32)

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

## Stress A/B (seeds 2 and 3, main abf2579 vs batched-append, interleaved, same machine)
Running.
