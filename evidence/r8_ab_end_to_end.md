# Round 8 A/B: cached decode attention end to end (Kaggle T4, 2 Dec 2026, code ffcf0c5)

Job `tc-r8-ab` (`tools/run_many.py`): practice (3 trials, HEAD) ; stress seed 2 with
`TC_EXECUTOR=fast/nodecattn` ; stress seed 2 with HEAD (cached decode attention on). Same VM, run in that
order (any drift penalises the cached run).

## Stress seed 2 (10 traces, judge-style score per trace; all exact, all guards pass)

| trace | family | n | without | with |
|---|---|---|---|---|
| 0 | burst | 1 | 11.46 | 11.53 |
| 1 | pressure | 14 | 15.46 | 16.05 |
| 2 | burst | 23 | 17.30 | 18.89 |
| 3 | pressure | 23 | 16.68 | 17.91 |
| 4 | burst | 6 | 15.44 | 15.97 |
| 5 | pressure | 7 | 14.45 | 15.38 |
| 6 | burst | 4 | 13.05 | 15.49 |
| 7 | pressure | 17 | 16.87 | 17.24 |
| 8 | burst | 16 | 17.78 | 19.06 |
| 9 | pressure | 23 | 16.49 | 16.73 |
| **mean** | burst | | **15.00** | **16.19** |
| **mean** | pressure | | **15.99** | **16.66** |

Decision: cached decode attention adopted (default on CUDA, own fallback tier).

## Practice (HEAD, 3 trials): all exact, guards pass

- Burst p95 TTFT: baseline 6947 ms, optimized 4113 ms -> 1.69x (16.9); ablation (HF forward) 1.11x.
- Pressure p95 worst gap: baseline 268 ms, optimized 176 ms -> 1.53x (15.3); ablation 0.99x.
- Forward costs (engine EMAs): baseline decode ~32 ms, chunk ~33 ms; optimized decode ~19-20 ms, chunk ~29 ms.

## Machine sensitivity (important)

On Colab (1 Dec) the same practice gave 1.97x / 2.36x: the reference engine (stock Transformers forward)
is host-bound, and the Kaggle VM's CPU makes it much faster (decode ~32 ms vs ~36-39 ms on Colab), while
our engine is GPU-bound. Scores therefore depend on the judge machine's CPU; GPU time per forward is the
lever that helps on every machine.

## Host overhead without the profiler (`tools/host_gaps.py`)

Intervals between consecutive forwards exceed their 5th percentile by only 4-5% of the replay span
(burst 240-275 ms of ~6.1 s; pressure 361-386 ms of ~7.6 s). Host overhead is not the bottleneck;
the 12% idle seen under the profiler was profiler overhead.
