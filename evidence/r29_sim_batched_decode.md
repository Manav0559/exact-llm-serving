# r29: expected value of exact batched decode (simulation, 3 Dec 2026)

`tools/diag_traces.py --seeds 1 2 3 --traces 10 --fast 17.5,25.7 --base <machine> --policies round batched:T[,scale]`
(30 traces; cost model `BatchedRoundSim` from the T4 measurements in
r28 and `r29_batched_gemv_b1_lmhead.md`: batched GEMVs ~3.1x one cuBLAS M=1 at B=1
and ~3.5x at B=8, lm_head 4.5 -> 9.0 ms, per-row non-GEMM work 3 ms + 4 ms per 1k context; all decodes of a round
run as one batched forward when at least T requests are decoding, commits in admission order, then the chunk).

| policy | Colab-like (37/40): burst | pressure | fast CPU (32/33): burst | pressure |
|---|---|---|---|---|
| round (shipped) | 19.20 | 19.19 | 17.33 | 16.50 |
| batched:2 | 19.30 | 20.00 | 18.30 | 19.93 |
| **batched:3** | **19.45** | **20.00** | **18.56** | **19.93** |
| batched:4 | 19.40 | 19.86 | 18.50 | 19.48 |
| batched:5 | 19.32 | 19.26 | 18.34 | 17.46 |
| batched:6 | 19.31 | 17.37 | 18.29 | 15.08 |
| batched:3, kernel 0.6x time (after tuning) | 19.67 | 20.00 | 19.31 | 20.00 |

Expected gain at T=3: ~+1 latency point (Colab-like CPU) to ~+4.7 (fast CPU), out of 40. Neither family loses on
either machine -> passes the AI advisor's build rule (>= +1 on a fast-CPU machine, no family loss).

Why a high threshold hurts Pressure: in a batched round all tokens are emitted at the end of the forward; in a
sequential round the first stream commits near the start. Switching between the two modes moves a steady
stream's commit from the start of one round to the end of the next, stretching that gap by up to a round.
With T=3 the four steady streams keep batching on almost always, so the switch is rare. Design consequence:
low threshold (3), and avoid frequent mode switches.
