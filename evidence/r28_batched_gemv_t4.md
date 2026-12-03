# r28: batched exact GEMV kernels on the T4: bit-exact on real weights, ~1.8x for 8 decodes (Colab, 3 Dec)

Code: main 0267a82 (twoclocks/triton_gemv.py first version: gemvx fixed at 32 lanes, no lm_head in the check).
Probe: `probes/batched_gemv_check.py`: real Qwen2.5-1.5B weights, layers 0 and 14, every decode Linear, both
families; 20,000 random activation rows per (Linear, family) in batches of B = 1, 2, 4, 8, each row compared with
F.linear(row) (stock cuBLAS M=1) bit for bit; timing = 8 separate F.linear calls vs one batched_linear(B = 8).

## Exactness (rows differing from cuBLAS M=1, of 20,000)

| Linear | gemvx (32 lanes) | gemv2t (16 x 512) | order found in r26/r27 |
|---|---|---|---|
| q_proj | 15,170 / 15,414 | **0 / 0** | gemv2T |
| k_proj | **0 / 0** | 3,604 / 4,496 | gemvx:32 |
| v_proj | **0 / 0** | 4,661 / 4,806 | gemvx:32 |
| o_proj | 16,108 / 16,059 | **0 / 0** | gemv2T |
| gate_proj | 19,997 / 19,998 | **0 / 0** | gemv2T |
| up_proj | 19,997 / 19,998 | **0 / 0** | gemv2T |
| down_proj (K 8960) | **0 / 0** | n/a | gemvx:32 |

(layer 0 / layer 14). The family predicted by the order probe is exact on every shape; the other family is not,
so the check discriminates.

## Speed (exact family only; ms, layer 0 / layer 14)

| Linear | 8x cuBLAS M=1 | batched B=8 | speedup |
|---|---|---|---|
| q_proj | 0.193 / 0.195 | 0.148 / 0.156 | 1.30 / 1.25 |
| k_proj | 0.291 / 0.214 | 0.155 / 0.119 | 1.87 / 1.80 |
| v_proj | 0.170 / 0.159 | 0.108 / 0.102 | 1.58 / 1.56 |
| o_proj | 0.260 / 0.193 | 0.189 / 0.147 | 1.37 / 1.31 |
| gate_proj | 0.982 / 0.958 | 0.461 / 0.500 | 2.13 / 1.92 |
| up_proj | 0.961 / 0.977 | 0.484 / 0.516 | 1.99 / 1.89 |
| down_proj | 0.936 / 0.935 | 0.539 / 0.520 | 1.74 / 1.80 |
| **per layer** | **3.79** | **2.08** | **1.82** |

## Reading
- 8 decodes' layer GEMVs: ~3.8 ms -> ~2.1 ms. Over 28 layers that is ~106 -> ~58 ms per round of 8 decodes
  (GEMV only; lm_head, norms and attention not included).
- The batched kernel is far from the weight-read floor (gate_proj: 27.5 MB, ~0.09 ms at T4 bandwidth vs 0.46 ms
  measured), so there is room: tile/warp tuning without changing the summation order.
- Not yet measured: lm_head (8 lanes) and batched B=1 (does B=1 match cuBLAS speed?), covered by the check on
  current main. Then Stage 3: engine integration behind an off-by-default flag, own fallback tier, selftest,
  same-machine A/B on practice and stress traces.
