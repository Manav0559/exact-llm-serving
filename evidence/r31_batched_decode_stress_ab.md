# r31: batched decode (TC_BATCH) stress A/B on one Colab T4 (3 Dec, in progress)

## Round timing (probes/batched_decode_check.py; singles via CUDA graphs vs one batched round, ms)

| main | B=2 | B=3 | B=4 | B=6 | B=8 |
|---|---|---|---|---|---|
| e0d00f0 graph segments | 36.4 -> 55.2 | 54.4 -> 58.9 | 73.0 -> 62.6 | 108.6 -> 67.6 | 146.0 -> 103.7 |
| 2d2f166 + tuned GEMV configs | 37.7 -> 38.9 | 55.0 -> 42.8 | 72.8 -> 45.7 | 108.7 -> 81.5 | 143.6 -> 82.0 |
| e847cc7 + qf in graph | 37.2 -> 39.8 | 55.3 -> 42.6 | 73.3 -> 50.1 | 108.3 -> 58.0 | 144.7 -> 96.3 |

Every run: bitwise 720 rows 0 logits diffs, oracle 0/8 mismatches, engine selftest ok (warmup 8.9-9.7 s).
B=8 still shows a step vs B=6 (open; probes/batched_profile.py on main ed628ff to explain it).

## Stress A/B, seed 2 x 10 traces (main 2d2f166, sequential on one machine)

All 30 replays: exact_opt = exact_base = 1.0, every guard passes.

| trace | off: score / ratio | TC_BATCH=3 | TC_BATCH=4 |
|---|---|---|---|
| 0 burst (n=1, 721-tok prompt) | 12.45 / 1.245 | 13.26 / 1.326 | 12.78 / 1.278 |
| 1 pressure | 20 / 2.409 | 20 / 2.252 | 20 / 3.082 |
| 2 burst | 20 / 2.296 | 20 / 3.483 | 20 / 3.719 |
| 3 pressure | 20 / 2.706 | 20 / 3.487 | 20 / 3.359 |
| 4 burst | 18.75 / 1.875 | 20 / 2.545 | 20 / 2.174 |
| 5 pressure | 20 / 2.582 | 20 / 2.212 | 20 / 2.309 |
| 6 burst | 19.30 / 1.930 | 20 / 3.448 | 17.03 / 1.703 |
| 7 pressure | 20 / 2.597 | 20 / 2.403 | 20 / 2.823 |
| 8 burst | 20 / 2.303 | 20 / 4.152 | 20 / 4.015 |
| 9 pressure | 20 / 2.087 | 20 / 3.687 | 20 / 2.648 |
| **mean burst / pressure** | **18.10 / 20.0** | **18.65 / 20.0** | **17.96 / 20.0** |

## Stress A/B, seed 3 x 10 traces (main e847cc7, same machine, sequential)

All 20 replays: exact_opt = exact_base = 1.0, every guard passes. br = batched rounds / batched rows.
(Recovered from the downloaded notebook outputs after the browser account switch.)

| trace | off: score / ratio (br, executor) | TC_BATCH=3: score / ratio (br, executor) |
|---|---|---|
| 0 burst | 20 / 2.297 (0/0, fast) | 20 / 3.809 (123/710, fast/batch) |
| 1 pressure | 15.49 / 1.549 | 20 / 2.608 (45/218) |
| 2 burst | 20 / 2.558 | 20 / 3.911 (77/455) |
| 3 pressure | 18.63 / 1.863 | 20 / 3.210 (43/255) |
| 4 burst | 20 / 2.354 | 20 / 3.421 (87/581) |
| 5 pressure | 20 / 2.883 | 20 / 2.899 (97/648) |
| 6 burst | 20 / 2.237 | 20 / 2.062 (48/219) |
| 7 pressure | 20 / 2.593 | 20 / 3.698 (84/480) |
| 8 burst | 20 / 2.617 | 20 / 4.353 (100/669) |
| 9 pressure | 20 / 2.767 | 20 / 3.058 (50/332) |
| **mean burst / pressure** | **20.0 / 18.83** | **20.0 / 20.0** |

The batched path ran on every trace (43-123 batched rounds per trace, executor fast/batch, no fallback).

## Decision
Adoption rule met: seed 2 Burst +0.55 (Pressure capped both), seed 3 Pressure +1.17 (Burst capped both); mean over
both seeds +0.43 per trace-family, no family loses, all 50 replays exact, all guards pass. Ratios rise on 16 of 20
trace runs at T=3. Recommended: TC_BATCH=3 on by default, then a full T4 re-verify (selftest, first_hit with a
>=3-decoder trace, practice, two fresh stress seeds) before re-tagging. TC_BATCH=4 (seed 2 only) was worse than 3.
