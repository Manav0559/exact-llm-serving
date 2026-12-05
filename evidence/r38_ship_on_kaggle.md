# r38: ship code final-3dec-b on a Kaggle T4 (second machine type, 4-6 Dec)

Job `tc-r34-ship-kaggle` (Kaggle T4, pinned stack: torch 2.12.0+cu126), working tree = main 28037c1 (engine =
final-3dec-b), no env vars except the dense first_hit knobs.

- Batched decode check: 720 rows, 0 logits differences, oracle 0/8; selftest ok, executor fast/batch, warmup 8.4 s.
  Round vs singles: B2 1.01x, B3 1.37x, B4 1.69x, B6 1.93x, B8 1.94x.
- Edge cases (`probes/edge_cases.py`): all exact, every guard passes, fast/batch + selftest ok:

| case | n | ratio | score | peak MiB |
|---|---|---|---|---|
| same768x24 | 24 | 3.56 | 20 | 6970 |
| ones24 | 24 | 3.67 | 20 | 4685 |
| max_mix | 24 | 3.12 | 20 | 6788 |
| nested | 14 | 3.84 | 20 | 6074 |
| pressure_max | 24 | 2.83 | 20 | 6851 |
| late_single | 1 | 1.20 | 12.04 | 4759 |

  (late_single = one request: chunk-bound, untouched by batching; known limit.)
- Dense first_hit (gap 0, 40 tokens): exact, 90 batched rounds / 575 rows, worst first-replay excess 9.0 ms.
- Stress seeds 14 and 15: 20/20 exact, 0 guard failures; Burst 20.0 / 19.93, Pressure 20.0 / 20.0.

Totals: 26/26 replays exact, 0 guard failures, executor fast/batch with selftest ok everywhere. The ship engine
is exact on a second T4 machine type (Kaggle) as well as Colab (r32, r36, r37).
