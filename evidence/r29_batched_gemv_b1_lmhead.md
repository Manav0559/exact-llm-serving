# r29: batched exact GEMV on the T4: per-Linear family map incl. lm_head, B=1 cost (Colab, 3 Dec)

Code: main dfb0b43 (batched gemvx takes lanes: 32 for k/v/down, 8 for lm_head; QWEN_DECODE_FAMILY map from r27).
Probe: `probes/batched_gemv_check.py`: real weights, layers 0 and 14 + lm_head; 20,000 random rows per Linear
(lm_head 2,000) in batches B = 1, 2, 4, 8, each row compared with F.linear(row) bit for bit.

Exactness: **0 differing rows for every Linear, lm_head included.**

| Linear (L0 / L14) | family | cuBLAS M=1 | 8x cuBLAS | batched B=1 | batched B=8 | speedup B=8 |
|---|---|---|---|---|---|---|
| q_proj | gemv2t | 0.051 / 0.042 | 0.280 / 0.266 | 0.157 / 0.137 | 0.188 / 0.161 | 1.49 / 1.65 |
| k_proj | gemvx:32 | 0.038 / 0.038 | 0.160 / 0.155 | 0.115 / 0.113 | 0.106 / 0.108 | 1.51 / 1.44 |
| v_proj | gemvx:32 | 0.037 / 0.038 | 0.155 / 0.293 | 0.113 / 0.182 | 0.108 / 0.170 | 1.44 / 1.73 |
| o_proj | gemv2t | 0.043 / 0.043 | 0.193 / 0.193 | 0.145 / 0.145 | 0.156 / 0.151 | 1.24 / 1.28 |
| gate_proj | gemv2t | 0.139 / 0.139 | 0.959 / 0.998 | 0.454 / 0.463 | 0.464 / 0.507 | 2.07 / 1.97 |
| up_proj | gemv2t | 0.140 / 0.150 | 0.973 / 1.008 | 0.459 / 0.482 | 0.477 / 0.503 | 2.04 / 2.00 |
| down_proj | gemvx:32 | 0.142 / 0.136 | 0.963 / 0.945 | 0.402 / 0.420 | 0.532 / 0.524 | 1.81 / 1.80 |
| lm_head | gemvx:8 | 4.172 | 33.067 | 4.475 | 9.015 | 3.67 |

(ms; 8x cuBLAS = 8 separate M=1 calls.)

## Reading
- B=8 costs about the same as B=1 (the kernel is not weight-read bound yet), and B=1 costs ~3x one cuBLAS call
  for the layer Linears. Break-even vs cuBLAS is therefore ~3-4 concurrent decodes; below that, cuBLAS wins.
- Both paths are exact, so the engine can choose per decode round: batched when the active decode count is >= a
  threshold, cuBLAS otherwise. lm_head is near parity at B=1 and 3.7x at B=8.
- The 8x-cuBLAS figure here (~0.96 ms for gate) is ~7x one call (0.139): launch overhead included, as in the engine
  without CUDA graphs. Inside CUDA graphs the per-call cost may be lower; the engine A/B decides.
- Next: tuning sweep (probes/batched_gemv_tune.py: block_n x warps x unroll, exact configs only).
