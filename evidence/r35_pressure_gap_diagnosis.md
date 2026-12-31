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

## Targeted repeat A/B on the borderline traces (3 repeats each, interleaved, same T4)

Our p95 worst gap (ms); every replay exact (18/18), no warnings.

| trace | final-3dec r1 / r2 / r3 | batch-stage1 r1 / r2 / r3 |
|---|---|---|
| 13/3 | 104 / 102 / 104 | 109 / 96 / 95 |
| 13/5 | 122 / 112 / 113 | 97 / 104 / 103 |
| 12/1 | 113 / 119 / 128 | 96 / 97 / 99 |
| **mean** | **113** | **99** |

Baseline worst gaps in the same 18 replays: 262-453 ms; ratios 2.33-4.05 (final-3dec) and 2.67-4.04 (batch-stage1);
no sub-cap trace in either build.

## Reading
- batch-stage1 lowers our worst gap by ~12% (lower in 8 of 9 pairs). That's less than the round speed-up (B = 8:
  81 -> 47 ms) suggests, because the worst round usually has fewer than 8 decoders and always includes a chunk.
- A trace falls below the cap only when the baseline's worst gap < 2x ours: < ~226 ms for final-3dec, < ~198 ms for
  batch-stage1. The baseline never went below 260 ms in 28 replays here, so both builds keep the cap on these traces.
- The r32 sub-cap results (1.48x, 1.73x) did not reproduce when each of the two traces was run once more
  (3.1x, 4.0x). Most likely a one-off stall on the shared Colab VM; neither build would prevent that.
- Decision unchanged: final-3dec stays shipped (r33 gate 4). The ~12% headroom is real but does not move points on a
  Colab-like judge.
