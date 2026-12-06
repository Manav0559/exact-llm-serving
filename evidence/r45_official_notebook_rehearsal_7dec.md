# r45: rehearsal of the rebuilt official notebook (final-7dec-a, Colab T4, 7 Dec)

`06_colab/OFFICIAL_RUN.ipynb` rebuilt from tag final-7dec-a (code ef3c3c1). Rehearsed as
`REHEARSAL_not_official_final-7dec-a.ipynb` on a fresh Colab T4 (Runtime -> Run all), with only the last cell
(results.zip download) replaced by a listing. Pinned stack from `kit/benchmark/setup_t4.py`. Practice run
(`tools/practice.py`, baseline / optimized / ablation, 3 trials each), judge-style scoring, run once:

| family | metric | baseline median | optimized median | ratio | exact | guards | score |
|---|---|---|---|---|---|---|---|
| Burst | p95 TTFT | 8404.0 ms | 2450.6 ms | 3.43x | yes | pass / pass | 20.0 |
| Pressure | p95 worst gap | 420.7 ms | 140.1 ms | 3.00x | yes | pass / pass | 20.0 |
| Burst (ablation) | p95 TTFT | 8404.0 ms | 7516.9 ms | 1.12x | yes | pass / pass | 11.18 |
| Pressure (ablation) | p95 worst gap | 420.7 ms | 458.5 ms | 0.92x | yes | pass / pass | 9.17 |

Pressure optimized makespans 4854 / 4624 / 5107 ms (r42 on final-3dec-c: 4704 / 4728 / 5208); peak allocated 5977 MiB.
Ratios are within run-to-run spread of r42 (3.12x / 3.38x); both families at the score cap. The change since r42
touches only the failure path of the warmup self-test, so no timed difference is expected.
Verdict: OFFICIAL_RUN.ipynb (final-7dec-a) ready.
