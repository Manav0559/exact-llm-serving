# r35: why Pressure traces sometimes score below the 2x cap (T4, shipped final-3dec engine, 4 Dec)

Tool: `tools/stress.py --only <traces> --gaps` (new): TCGAP line with both engines' Pressure metrics and the largest
steady-stream token gaps (gap ms, start ms, stream) of our replay. Pressure ratio = baseline p95 worst gap / ours.

## Seeds 12 and 13, Pressure traces, re-run on a fresh T4 (r32 ran the same traces on another T4)

| trace | baseline worst gap | ours | ratio now | ratio in r32 |
|---|---|---|---|---|
| 12/1 | 280 | 133 | 2.11 | 3.51 |
| 12/3 | 428 | 119 | 3.60 | 2.40 |
| 12/5 | 404 | 124 | 3.26 | 3.44 |
| 12/7 | 422 | 108 | 3.91 | 3.93 |
| 12/9 | 428 | 107 | 4.00 | **1.73** |
| 13/1 | 348 | 113 | 3.08 | **1.48** |
| 13/3 | 264 | 131 | **2.01** | 2.63 |
| 13/5 | 384 | 159 | 2.42 | 3.94 |
| 13/7 | 260 | 98 | 2.65 | 3.04 |
| 13/9 | 386 | 117 | 3.30 | 4.11 |

All replays exact. The r32 sub-cap traces (12/9 at 1.73x, 13/1 at 1.48x) are at 4.0x and 3.1x now; other traces
moved the other way. So the sub-cap results are run-to-run variance, not a structural loss. The simulator (which has
no machine noise) predicts no sub-cap Pressure trace on these seeds either.

## What sets the two sides
- Baseline worst gap varies 260-430 ms between traces and runs (host-bound reference on a 2-vCPU Colab VM).
- Ours is 98-159 ms. The worst gap is shared by all four steady streams at the same instant (one heavy round:
  the batched decode of every decoding request, up to B = 8 at ~81 ms on final-3dec, plus one prefill chunk of
  ~25-28 ms). That is the round batched-append shortens (B = 8: 81 -> 52 ms, r33).
- Margin: a trace drops below the cap when baseline/ours < 2, i.e. our heavy round > half the baseline's worst gap.
  With baseline gaps as low as 260 ms, rounds above ~130 ms are at risk; 3 of 10 traces here had ours >= 131 ms.

Targeted repeat A/B on the borderline traces (13/3, 13/5, 12/1; 3 repeats each, final-3dec vs batch-stage1): running.
