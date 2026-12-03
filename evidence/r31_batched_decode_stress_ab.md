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

## Seed 3 (main e847cc7)
- off: Burst 20.0, Pressure 18.83 (n = 5 each).
- TC_BATCH=3: was running when the browser session dropped (account switch); result pending.

Decision pending seed 3 (adoption rule: >= +0.5 on both seeds or clearly positive mean, no Pressure loss, all exact).
