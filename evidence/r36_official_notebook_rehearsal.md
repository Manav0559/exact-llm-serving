# r36: rehearsal of 06_colab/OFFICIAL_RUN.ipynb end to end on a fresh Colab T4 (4 Dec)

What was run: the official notebook file itself (sha1 8dd3afdd...), uploaded into a fresh Colab runtime in the
user's current Google account, Runtime -> Run all. The only change: the last cell (`files.download` of
results.zip) was replaced by a listing of results/ so nothing was downloaded to the user's machine. The Drive copy
is named `REHEARSAL_not_official_4dec.ipynb`.

Checks:
- Embedded code = tag final-3dec (1350783): 102/102 files byte-identical (local check before the run).
- Cells: GPU Tesla T4 15360 MiB; "extracted code 1350783"; T4 environment verified; practice.py ran; results/
  holds practice.json, summary.json, traces.json; environment: Tesla T4, Intel Xeon @ 2.00GHz x 2,
  torch 2.12.0+cu126, transformers 5.15.1, target revision 8faed761.

practice.py judge-style summary (medians of 3 trials):

| workload | metric | baseline | optimized | ratio | score | ablation ratio |
|---|---|---|---|---|---|---|
| Burst | p95 TTFT | 7700 ms | 2439 ms | 3.16x | 20.0 | 1.05x (10.5) |
| Pressure | p95 worst gap | 396 ms | 104 ms | 3.80x | 20.0 | 1.22x (12.2) |

Every replay exact (exact_fraction 1.0), both guards pass. Pressure optimized trials: worst gap 101.9 / 114.9 /
104.2 ms; p95 TTFT 3650 / 3719 / 3639 ms (baseline ~12.06 s).

Conclusion: the official notebook works unattended on a fresh runtime and produces full marks on the practice
workloads. The user's own run (with the download cell) produces the official results/.
