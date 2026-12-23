# r37: rehearsal of the rebuilt OFFICIAL_RUN.ipynb (tag final-3dec-b) on a fresh Colab T4 (6 Dec IST)

Same procedure as r36: the file `06_colab/OFFICIAL_RUN.ipynb` (4 Dec 18:45 build) uploaded to a fresh runtime in the
user's current Google account, Runtime -> Run all; only the last cell (results.zip download) replaced by a listing.
Drive copy: `REHEARSAL_not_official_final-3dec-b.ipynb`.

- Embedded code = tag final-3dec-b (12ece9b): 103/103 files byte-identical (local check).
- GPU Tesla T4; environment verified (torch 2.12.0+cu126, transformers 5.15.1, triton 3.7.0, so the new
  "batch only with Triton on CUDA" guard keeps batching on); results/ written (practice.json, summary.json, traces.json).

| workload | metric | baseline | optimized | ratio | score | ablation ratio |
|---|---|---|---|---|---|---|
| Burst | p95 TTFT | 8855 ms | 2413 ms | 3.67x | 20.0 | 1.11x (11.1) |
| Pressure | p95 worst gap | 408 ms | 117 ms | 3.50x | 20.0 | 0.93x (9.35) |

Every replay exact, both guards pass. Pressure optimized trials: worst gap 114.0 / 139.9 / 116.6 ms.
Compared with r36 (final-3dec, other machine): Burst 3.16x -> 3.67x, Pressure 3.80x -> 3.50x; both full marks.

Conclusion: the notebook the user will run for the official numbers works unattended and scores full marks.
