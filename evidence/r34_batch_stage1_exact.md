# r34: parked branch batch-stage1 (batched-append + fp32 AV staging default): exact with no env vars (4 Dec)

Code: branch batch-stage1 d8e0ae4 (= batched-append 16039f4 + main + TC_BD_STAGE default 1). CPU tests 22/22.
Machine: fresh Colab T4 (new runtime), torch 2.12.0+cu126, transformers 5.15.1; no TC_ environment variables.

- batched_decode_check: 720 rows, 0 logits differences; oracle 0/8; selftest ok, executor fast/batch, warmup 10.9 s.
  Round singles -> batched (ms): B2 35.2 -> 32.2 (1.09) | B3 53.1 -> 34.7 (1.53) | B4 70.2 -> 37.0 (1.90) |
  B6 105.1 -> 41.5 (2.53) | B8 141.5 -> 46.5 (3.04).
- first_hit dense (FH_GAP_MS=0, FH_OUT=40): exact, fast/batch, selftest ok, 90 batched rounds / 575 rows.
- Practice and stress seeds 14/15 were stopped on purpose: the branch is parked (r33 gate 4), so the T4 time went to
  diagnosing sub-cap Pressure traces of the shipped build instead.

Status: parked, exact on the default path; adopt only if the r33 conditions change.
