# r40: many replays in one process, and stress seed 17 (Colab T4, 6 Dec)

Code: ship engine final-3dec-b + `tools/replay_leak.py` (commit cda9a08). Colab T4, pinned stack. Run once.

## Replays in one process (`tools/replay_leak.py --cuda --replays 30`)

The judge calls the factory again for every measured replay in the same worker process. This runs 30 replays
back to back (4-12 requests each, prompts of 1-768 tokens, half sharing a prefix, outputs 1-64; every fourth
replay is the ablation variant), checks every token against the reference, then frees the engine.

| | result |
|---|---|
| replays exact | 30 / 30 |
| engines alive after each replay | 0 |
| live tensors, replay 1 -> 29 | 12758 -> 12758 (growth 0) |
| CUDA allocated, replay 1 -> 29 | 4456.9 -> 4456.9 MiB (growth 0) |

Nothing a replay creates survives it, so each measured replay starts from the same state (the problem statement
requires an empty queue, KV state and prefix cache on every call). Same check on CPU: 20 / 20 exact, growth 0.

## Stress seed 17 (`tools/stress.py --traces 10 --seed 17`)

| trace | family | exact (opt / base) | ratio | score | guards |
|---|---|---|---|---|---|
| 0 | burst | 1.0 / 1.0 | 3.480 | 20 | pass / pass |
| 1 | pressure | 1.0 / 1.0 | 2.909 | 20 | pass / pass |
| 2 | burst | 1.0 / 1.0 | 3.551 | 20 | pass / pass |
| 3 | pressure | 1.0 / 1.0 | 2.371 | 20 | pass / pass |
| 4 | burst | 1.0 / 1.0 | 4.228 | 20 | pass / pass |
| 5 | pressure | 1.0 / 1.0 | 2.072 | 20 | pass / pass |
| 6 | burst | 1.0 / 1.0 | 4.101 | 20 | pass / pass |
| 7 | pressure | 1.0 / 1.0 | 3.323 | 20 | pass / pass |
| 8 | burst | 1.0 / 1.0 | 4.686 | 20 | pass / pass |
| 9 | pressure | 1.0 / 1.0 | 4.025 | 20 | pass / pass |

Mean score 20.0 in both families.

## Verdict

No leak across replays, every token exact, every guard passes. Ship engine unchanged.
