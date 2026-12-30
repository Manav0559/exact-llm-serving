# r51: the organisers' canary (Kaggle T4, 31 Dec)

`r51_official_canary/public-oracle.json` is the organisers' file: one 16-token prompt and four expected tokens from a Colab
T4. Script: `tools/canary.py`; the run used an earlier draft of it with the same checks, on main d6eb0f0.

| Version | One request | 8 copies at once |
|---|---|---|
| Oracle | 16, 13, 220, 16: match | - |
| Baseline | match | match |
| Optimized (`submission.py`, self-test ok, batched decode on) | match | match |
| Ablation (`submission.py`) | match | match |

GPU, torch, transformers and model revision equal those in the file.
