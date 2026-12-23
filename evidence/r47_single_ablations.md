# r47: single-mechanism ablations (Kaggle T4, 17 Dec)

`python tools/ablations.py`: for TC_ABLATE=batch and TC_ABLATE=prefix, baseline / optimized / ablation on both
public workloads, 3 trials each (fresh engine per trial). The ablation keeps every other optimized mechanism and
switches off only the named one. Medians of 3 trials; exact = lowest of the 3. Raw: `r47_single_ablations/*/summary.json`.

| ablation | workload | variant | exact | p95 TTFT ms | p95 worst gap ms | makespan ms | peak MiB | batched rounds | prefix chunks reused |
|---|---|---|---|---|---|---|---|---|---|
| batch | burst | baseline | 1.000 | 7140.3 | - | 10229.6 | 4574.5 | 0 | 0 |
| batch | burst | optimized | 1.000 | 2207.0 | - | 3423.4 | 5834.8 | 43 | 6 |
| batch | burst | ablation | 1.000 | 3694.8 | - | 5566.5 | 5834.7 | 0 | 6 |
| batch | pressure | baseline | 1.000 | 10729.4 | 293.2 | 12026.8 | 4792.9 | 0 | 0 |
| batch | pressure | optimized | 1.000 | 3499.7 | 96.7 | 4345.1 | 5976.5 | 48 | 4 |
| batch | pressure | ablation | 1.000 | 6209.3 | 170.1 | 7175.9 | 5976.5 | 0 | 4 |
| prefix | burst | baseline | 1.000 | 6972.9 | - | 10009.7 | 4574.5 | 0 | 0 |
| prefix | burst | optimized | 1.000 | 2275.4 | - | 3497.6 | 5834.8 | 43 | 6 |
| prefix | burst | ablation | 1.000 | 2449.1 | - | 3650.7 | 5750.7 | 44 | 0 |
| prefix | pressure | baseline | 1.000 | 10608.6 | 275.5 | 11890.7 | 4587.9 | 0 | 0 |
| prefix | pressure | optimized | 1.000 | 3498.6 | 100.4 | 4341.3 | 5976.5 | 48 | 4 |
| prefix | pressure | ablation | 1.000 | 3694.1 | 94.8 | 4526.8 | 5751.3 | 51 | 0 |

Judge-style scores (this run's own baseline, from `judge_style_*` in the raw files): batched decode off -> 19.33 Burst,
17.23 Pressure; every other optimized and ablation entry 20.0; guards pass on all.
Measured effects: batched decode off -> Burst p95 TTFT +67%, Pressure p95 worst gap +76%. Prefix reuse off ->
Burst p95 TTFT +8%, Pressure p95 TTFT +6%, Pressure p95 worst gap -6% (94.8 vs 100.4 ms; prefix reuse lowers
TTFT but the worst steady gap is slightly higher with it on this trace). Kaggle development measurement; the
Colab notebook 06_colab/EXTRA_ABLATIONS.ipynb repeats it on a Colab T4.

Figure and CSV: `r47_single_ablations/figures/ablations.png`, `ablations.csv` (made by `python tools/ablation_figure.py --runs evidence/r47_single_ablations --out evidence/r47_single_ablations/figures`; after `python tools/ablations.py` on a new machine, `python tools/ablation_figure.py` reads results/ and writes results/figures/).
