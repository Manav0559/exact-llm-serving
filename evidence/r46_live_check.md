# r46: live-check rehearsal on the ship code (Kaggle T4, 17 Dec)

Code: branch report-evidence (d27f3c2) = tag `final-7dec-a` engine + README and tools/ablations.py.
Command: `python tools/live_check.py --baseline` (default mini-trace: four shortest public Burst requests;
four public steady streams + the first two 768-token Pressure prompts). Raw: `r46_live_check/live_check.json`.

| workload | variant | exact | p95 TTFT ms | p95 worst steady gap ms | makespan ms |
|---|---|---|---|---|---|
| burst_mini (4 requests) | baseline | 1.000 | 167.1 (p95 of 4) | - | - |
| burst_mini | optimized | 1.000 | 87.9 | - | 1125.3 |
| pressure_mini (6 requests) | baseline | 1.000 | 2466.7 | 231.2 | 8349.5 |
| pressure_mini | optimized | 1.000 | 850.1 | 90.7 | 2593.9 |

Optimized counters: executor fast/batch, self-test ok, final logits all; Burst mini reused 1 prefix chunk
(full prompt hit 1). Tool output ends with "ALL OPTIMIZED OUTPUTS EXACT". Colab notebook for the user's own
rehearsal: 06_colab/LIVE_CHECK_REHEARSAL.ipynb (outside the repo).
