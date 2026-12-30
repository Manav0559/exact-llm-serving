# r49: the official test repeated on another Colab T4 (29 Dec)

Run by Manav with the prepared notebook: the same command and three trials per variant as `../results/`. Raw data:
`r49_repeat_29dec/`. Check it with `python tools/check_results.py evidence/r49_repeat_29dec`.

| Workload | Metric | Baseline | Optimized | Ratio | 18 Dec run (`../results/`) |
|---|---|---|---|---|---|
| Burst | p95 time to first token | 8476.75 ms | 2561.85 ms | 3.31x | 3.62x |
| Pressure | p95 worst gap | 398.91 ms | 118.82 ms | 3.36x | 3.44x |

Medians of three trials. All 18 trials are exact and every guard passes. Ablation: 1.19x Burst, 0.94x Pressure.

Verdict: agrees with the 18 December run. The official numbers stay those in `../results/`, which was chosen before it started.
