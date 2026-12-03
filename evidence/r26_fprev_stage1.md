# r26: Stage 1 of exact batched decode: cuBLAS M=1 summation order recovered and verified (Colab T4, 3 Dec)

Setup: Colab Tesla T4, torch 2.12.0+cu126, cuBLAS 12.6.4.1 (pinned stack, kit/benchmark/setup_t4.py), code 1c9419d
(branch fprev-stage1). Probe: `probes/fprev_gemv.py --shape {k_proj,q_proj}` (FPRev pair probing at the full K = 1536,
union-find tree build, bias probed as an extra leaf, validation on random rows vs F.linear, bit for bit after fp16).

## Results

| Linear | cuBLAS kernel (profiler guard) | pairs probed | bad outputs | row-shift diffs | tree | validation rows | exact epilogue |
|---|---|---|---|---|---|---|---|
| k_proj 1536->256 +bias | gemvx<...,false,true,true,false,7,...> grid 64 (= oracle) | 1,178,880 | 0 | 0 / 4000 | 1535 merges, 0 inconsistent | 999,936 | post32: 0 mismatches (post16: 236,920) |
| q_proj 1536->1536 +bias | gemv2T_kernel_val<...> grid 192 (= oracle) | 1,178,880 | 0 | 0 / 4000 | 1535 merges, 0 inconsistent | 999,936 | post32: 0 mismatches (post16: 235,569) |

Bias: inside neither tree (its LCA with every leaf is the root): y = fp16(fp32(root) + fp32(bias)), one rounding.
Merge lists: `evidence/fprev/merges_{k_proj,q_proj}.json`, rebuilt from the structure below by `tools/fprev_rebuild.py`
and sha256-identical to the T4 output (k 0e4b92bc..., q 994e0364...).

## The two orders (fp32 adds)

- **gemvx (k_proj, v_proj; block 32x4):** 32 lanes per output row. Lane l sums x_l, x_{l+32}, ..., x_{l+1504}
  sequentially (48 terms). Then shuffle-down tree: lane l += lane l+16, then +8, +4, +2, +1; root = lane 0.
- **gemv2T (q_proj; and by kernel family o/gate/up, to be confirmed per shape):** 16 lanes per output row, K in three
  512-element segments. In segment s, lane l sums s*512 + l, +16, ... (32 terms, fresh accumulator). Per lane:
  (seg0 + seg1) + seg2. Then the 16 lane sums are added strictly in order: ((lane0 + lane1) + lane2) + ... + lane15.

## Decision
Stage 1 kill rule passed in one session: bit-exact match on ~1e6 rows for both kernel families. Next (Stage 2):
o_proj / gate / up (gemv2T, other N), down_proj (gemvx, K = 8960: probe in <= 2048-position windows) and lm_head
(gemvx<true>, block 8x16); then a structure-mirroring batched Triton kernel (B rows share each weight read) and
a speed check against B single M=1 calls. Engine (tag final-2dec-b) untouched.

Caveat: these orders hold for this cuBLAS build (12.6.4.1), this GPU (T4, sm_75), these shapes and aligned fresh
tensors (cuBLASLt picks kernels by pointer alignment). The engine integration must carry a profiler guard.
