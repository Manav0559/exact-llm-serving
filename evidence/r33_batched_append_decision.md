# r33: in-graph cache appends for the batched round (branch `batched-append`): exact and faster, not adopted (3-4 Dec)

## What the branch does
Per-request K/V and cached-attention row appends are written inside the graph segments by a pointer-table Triton
kernel (pure copies); buffers are reserved once per round with `append_kv`'s ownership/growth rules; the eager phase
per request is attention's matmul, softmax, matmul. Optional fp32 AV staging (`TC_BD_STAGE=1`).

## T4 (Colab, same machine as r32)
- Exact: 720 rows 0 diffs, oracle 0/8, selftest ok (warmup 10.5 s; 11.2 s with staging); staging also exact.
- Round vs singles: B3 1.41x, B4 1.76x, B6 2.34x, B8 2.81x (main: 1.26/1.65/1.73/1.75); staging B8 2.95x.
- Profile B8: host 94.9 -> 50.5 ms, GPU idle 55.3 -> 20.9 ms.
- Stress A/B seed 2 vs main (interleaved): all 20 replays exact, guards pass. Pressure ratios up 5/5 (+19-65%),
  Burst batching traces 2 up / 2 down (within the +-25% run-to-run noise); every batching trace capped at 20.
  Trace 0 never batches (1.37 -> 1.25 is noise). Seed 3: see `r33_batched_append_t4.md`.

## Pre-registered test (PROCESS_LOG, written before seed 3) item 4: points on judge-machine models
`tools/diag_traces.py --seeds 1 2 3 4 5 --traces 10 --fast 17.5,25.7 --base <machine> --policies round batchedm:...`
with the measured round times of each build (`MeasuredBatchedSim`). Mean score per family (Burst / Pressure):

| reference engine (decode/chunk ms) | no batching | final-3dec | batched-append |
|---|---|---|---|
| 37/40 (Colab-like) | 19.44 / 19.11 | 19.79 / 20.00 | 19.80 / 20.00 |
| 32/33 (fast CPU) | 17.64 / 16.44 | 19.40 / 20.00 | 19.46 / 20.00 |
| 28/30 | 15.63 / 14.47 | 19.07 / 19.96 | 19.13 / 20.00 |
| 25/27 (extreme) | 13.74 / 12.95 | 18.42 / 18.94 | 18.59 / 20.00 |

The branch gains <= 0.06 points on the fast-CPU model (bar: 0.5). The shipped batching already reaches the Pressure
cap there; Burst is limited by prefill, which batching does not touch. Only on the extreme model does the branch
help (+1.06 Pressure).

## Decision
Not adopted; `final-3dec` stays the ship. The branch stays as a ready contingency (exact on the T4, tested on CPU
with growth/alternation/prefix-sharing). Side result: on the fast-CPU model the shipped batching is worth
~+2.7 points per family over no batching.
