# r42: rehearsal of the rebuilt official notebook (final-3dec-c, Colab T4, 6 Dec)

`06_colab/OFFICIAL_RUN.ipynb` rebuilt from tag final-3dec-c (code ae2c693; embedded zip 115 files, wider self-test
present). Rehearsed as `REHEARSAL_not_official_final-3dec-c.ipynb` on a fresh Colab T4: Runtime -> Run all, with
only the last cell (results.zip download) replaced by a listing. Pinned stack installed by `kit/benchmark/setup_t4.py`.
Practice run (`tools/practice.py`, baseline / optimized / ablation, 3 trials each), judge-style scoring:

| family | metric | baseline median | optimized median | ratio | exact | guards | score |
|---|---|---|---|---|---|---|---|
| Burst | p95 TTFT | 8173.9 ms | 2621.2 ms | 3.12x | yes | pass / pass | 20.0 |
| Pressure | p95 worst gap | 448.4 ms | 132.8 ms | 3.38x | yes | pass / pass | 20.0 |
| Burst (ablation) | p95 TTFT | 8173.9 ms | 7963.8 ms | 1.03x | yes | pass / pass | 10.26 |
| Pressure (ablation) | p95 worst gap | 448.4 ms | 432.8 ms | 1.04x | yes | pass / pass | 10.36 |

Pressure optimized trials: makespan 4704 / 4728 / 5208 ms vs baseline ~14.7-15.3 s; peak allocated 5977 MiB.
Ratios are a little below r37 (3.67x / 3.50x, final-3dec-b) on a different Colab machine; both are above the 2x cap,
so the score is the same. The notebook is ready for the official run; runtime released afterwards.
