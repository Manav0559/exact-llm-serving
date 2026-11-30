# T4 round 6 (1 Dec 2026): practice run on HEAD a9edfcb, and frozen-vs-HEAD A/B

## `python tools/practice.py` (3 trials per variant), all 18 trials exact
| Workload | Variant | p95 TTFT ms (3 trials) | worst gap ms | makespan ms |
|---|---|---|---|---|
| burst | baseline | 8721 / 8764 / 9413 | - | 12730 / 12598 / 13095 |
| burst | optimized | 4408 / 4438 / 4461 | - | 6575 / 6601 / 6662 |
| burst | ablation | 7903 / 8312 / 8188 | - | 12113 / 12416 / 12644 |
| pressure | baseline | 13745 / 13582 / 13286 | 450 / 492 / 433 | 15416 / 15219 / 14796 |
| pressure | optimized | 7061 / 7074 / 7100 | 190 / 191 / 191 | 8170 / 8192 / 8222 |
| pressure | ablation | 13247 / 13162 / 13511 | 395 / 426 / 496 | 15389 / 15452 / 15693 |

Judge-style: Burst ratio 1.97 (19.75 pts), Pressure ratio 2.36 (20 pts). Peak allocated 3.1-3.7 GB.

## A/B: frozen commit caa0b0c vs HEAD, optimized only, interleaved on the same T4
| Run (in order) | Burst p95 TTFT ms | Pressure worst gap ms | engine decode EMA ms |
|---|---|---|---|
| caa0b0c #1 | 4145 / 4188 / 4166 | 184.1 / 181.5 / 182.2 | 19.4 |
| HEAD #1 | 4248 / 4264 / 4261 | 187.7 / 187.2 / 183.0 | 19.8 |
| caa0b0c #2 | 4284 / 4319 / 4302 | 188.6 / 185.2 / 185.4 | 19.9 |
| HEAD #2 | 4392 / 4421 / 4466 | 198.9 / 196.0 / 193.5 | 20.6 |

Reading: times rise monotonically with session time regardless of code (decode EMA 19.4 -> 20.6 ms):
the T4 slows under sustained load (clock/thermal drift). Drift-adjusted, HEAD and caa0b0c differ by
< 1%, so there is no code regression; the hot path is unchanged (only Python flag checks were added).
Implication: run order and session length on a drifting T4 move a ratio by ~5%; the judge measures
baseline and optimized separately, so a margin over 2x matters.
