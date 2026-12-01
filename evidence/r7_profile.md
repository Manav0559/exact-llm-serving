# Round 7: T4 kernel profile (Kaggle T4, code 816c2a4, 1 Dec 2026)

Source: `probes/profile_forward.py` on a Kaggle Tesla T4 (same pinned stack; calibration 19.05 ms
decode / 27.78 ms chunk, matching Colab). Raw PROF lines:

```
PROF {"tag": "gpu_before", "state": "675 MHz, 5000 MHz, 28.12 W, 45, 0x0000000000000000\n300 MHz, 405 MHz, 10.33 W, 48, 0x0000000000000001"}
PROF {"tag": "executor", "g1": true, "g128": true, "graph_error": null}
PROF {"tag": "micro", "kind": "chunk", "n": 5, "wall_unprofiled_ms": 26.76, "gemm": 18.55, "attn": 0.0, "other": 6.55, "memcpy": 0.17, "busy": 25.15, "span": 26.88, "kernels": 1418, "idle_in_wall_ms": 1.61}
PROF {"tag": "micro", "kind": "chunk_final", "n": 1, "wall_unprofiled_ms": 31.31, "gemm": 23.21, "attn": 0.0, "other": 7.38, "memcpy": 0.2, "busy": 30.79, "span": 32.03, "kernels": 1455, "idle_in_wall_ms": 0.52}
PROF {"tag": "micro", "kind": "decode", "n": 60, "wall_unprofiled_ms": 21.75, "gemm": 14.94, "attn": 0.15, "other": 5.98, "memcpy": 0.04, "busy": 21.11, "span": 22.47, "kernels": 1594.0, "idle_in_wall_ms": 0.64}
PROF {"tag": "replay", "workload": "pressure", "wall_ms": 8155.9, "gpu_busy_ms": 7168.0, "gpu_idle_ms": 987.9, "idle_frac": 0.121, "kernels": 563198, "gemm": 5364.81, "attn": 32.47, "other": 1749.49, "memcpy": 21.24, "steps": 63, "counters": {"forwards_prefill": 48, "forwards_decode": 308, "prefix_chunks_reused": 4, "full_prompt_hits": 0, "follower_tokens": 0, "fast_selftest": "ok", "executor": "fast", "final_logits": "all", "calib_decode_ms": 19.05, "calib_chunk_ms": 27.78}}
PROF {"tag": "replay", "workload": "burst", "wall_ms": 6620.5, "gpu_busy_ms": 5861.6, "gpu_idle_ms": 758.9, "idle_frac": 0.115, "kernels": 478433, "gemm": 4430.27, "attn": 29.52, "other": 1385.98, "memcpy": 15.86, "steps": 58, "counters": {"forwards_prefill": 24, "forwards_decode": 276, "prefix_chunks_reused": 6, "full_prompt_hits": 2, "follower_tokens": 0, "fast_selftest": "ok", "executor": "fast", "final_logits": "all", "calib_decode_ms": 19.05, "calib_chunk_ms": 27.78}}
PROF {"tag": "gpu_after", "state": "585 MHz, 5000 MHz, 29.28 W, 58, 0x0000000000000000\n300 MHz, 405 MHz, 9.93 W, 42, 0x0000000000000001"}
```

Note: the replay idle (12%) was measured under the CPU profiler, which inflates host gaps;
unprofiled per-forward idle is 0.5-1.6 ms. Not acted on until measured without the profiler.

## Decode: kernels per decode (768-token prompt, decodes 20-30; ms per decode, calls per decode)

```
 7.989ms  112  gemv2T (cuBLAS fp16 Linear, M=1)
 3.523ms   84  cublas gemvx fp16 (Linear)
 2.242ms    1  cublas gemvx fp16 (lm_head)
 1.251ms   56  elementwise direct_copy  <- SDPA math: repeat_interleave of float K and V (GQA expand)
 1.218ms   58  vectorized Mul (tensor*scalar) <- SDPA math: K^T * sqrt(scale) over the whole cache
 0.617ms   28  cublas gemvx fp32 (attention q.K^T)
 0.614ms  142  unrolled direct_copy
 0.573ms   28  cublas gemvx fp32 (attention p.V)
 0.550ms  169  elementwise Mul
 0.322ms   57  reduce Mean (RMSNorm)
 0.253ms  112  add
 0.237ms  113  vectorized (misc)
 0.235ms   56  CatArrayBatchedCopy_vectorized (KV append)
 0.216ms  115  float16 copy (half->float)
 0.216ms   56  CatArrayBatchedCopy (KV append)
 0.202ms   85  vectorized Mul
 0.176ms   56  neg (RoPE)
 0.157ms   28  reduce and (_safe_softmax)
 0.154ms   28  softmax_warp_forward (SDPA math)
```

Finding: decode attention (no mask, enable_gqa=True) runs PyTorch's **math** SDPA backend on sm_75
(fp32 upcast, repeat_interleave, scale, gemv, _safe_softmax), not the memory-efficient kernel.
The oracle runs the same path. The two whole-cache passes (expand copy + scale) cost ~2.5 ms/decode.

## Prefill chunks: kernels per chunk (chunk index 1 / 3 / 5 of a 768-token prompt)

```
===== chunk1 span ms 24.78
 8.843ms    54  turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_tn
 6.110ms    54  turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_tn
 1.272ms   222  void at::native::elementwise_kernel | BinaryFunctor MulFunctor
 1.255ms    28  turing_fp16_s1688gemm_fp16_128x128_ldg8_relu_f2f_tn
 0.728ms    27  fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEffAttention::AttentionKernel<cutlass::half_t, cutlass::arc
 0.721ms    56  turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_stages_32x1_tn
 0.673ms   113  nymous namespace)::CatArrayBatchedCopy | 
 0.660ms    27  :native::vectorized_elementwise_kernel | BinaryFunctor MulFunctor
 0.484ms    82  :native::vectorized_elementwise_kernel | 
 0.455ms    55  void at::native::reduce_kernel | ReduceOp MeanOps
 0.332ms    56  t::native::unrolled_elementwise_kernel | direct_copy_kernel_cuda
 0.332ms    54  void at::native::elementwise_kernel | direct_copy_kernel_cuda
 0.315ms   110  :native::vectorized_elementwise_kernel | CUDAFunctor
 0.281ms    56  void at::native::elementwise_kernel | CUDAFunctor
 0.210ms    56  void cublasLt::splitKreduce_kernel | 
 0.205ms    56  void at::native::elementwise_kernel | neg_kernel_cuda
===== chunk3 span ms 27.65
 8.952ms    54  turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_tn
 6.455ms    54  turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_tn
 1.670ms    27  fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEffAttention::AttentionKernel<cutlass::half_t, cutlass::arc
 1.483ms   222  void at::native::elementwise_kernel | BinaryFunctor MulFunctor
 1.365ms    28  turing_fp16_s1688gemm_fp16_128x128_ldg8_relu_f2f_tn
 0.895ms   113  nymous namespace)::CatArrayBatchedCopy | 
 0.827ms    56  turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_stages_32x1_tn
 0.660ms    27  :native::vectorized_elementwise_kernel | BinaryFunctor MulFunctor
 0.657ms    54  void at::native::elementwise_kernel | direct_copy_kernel_cuda
 0.548ms    82  :native::vectorized_elementwise_kernel | 
 0.525ms    55  void at::native::reduce_kernel | ReduceOp MeanOps
 0.399ms    56  t::native::unrolled_elementwise_kernel | direct_copy_kernel_cuda
 0.350ms   110  :native::vectorized_elementwise_kernel | CUDAFunctor
 0.332ms    56  void at::native::elementwise_kernel | CUDAFunctor
 0.249ms    56  void cublasLt::splitKreduce_kernel | 
 0.239ms    56  void at::native::elementwise_kernel | neg_kernel_cuda
===== chunk5 span ms 32.03
11.840ms    57  turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_tn
 6.598ms    56  turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_tn
 2.600ms    28  fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEffAttention::AttentionKernel<cutlass::half_t, cutlass::arc
 1.493ms   226  void at::native::elementwise_kernel | BinaryFunctor MulFunctor
 1.353ms    28  turing_fp16_s1688gemm_fp16_128x128_ldg8_relu_f2f_tn
 0.971ms    56  void at::native::elementwise_kernel | direct_copy_kernel_cuda
 0.971ms   113  nymous namespace)::CatArrayBatchedCopy | 
 0.818ms    56  turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_stages_32x1_tn
 0.685ms    28  :native::vectorized_elementwise_kernel | BinaryFunctor MulFunctor
 0.562ms    85  :native::vectorized_elementwise_kernel | 
 0.533ms    57  void at::native::reduce_kernel | ReduceOp MeanOps
 0.405ms    58  t::native::unrolled_elementwise_kernel | direct_copy_kernel_cuda
 0.357ms   114  :native::vectorized_elementwise_kernel | CUDAFunctor
 0.326ms    56  void at::native::elementwise_kernel | CUDAFunctor
 0.245ms    56  void cublasLt::splitKreduce_kernel | 
 0.235ms    56  void at::native::elementwise_kernel | neg_kernel_cuda
```

Finding: masked chunks run the memory-efficient CUTLASS kernel (fmha_cutlassF ..._sm75); GEMMs are
~18.6-25 ms; non-GEMM extras ~6.5 ms (RoPE/norm muls ~2 ms, KV cat 0.7-1.0 ms, repeat_kv copy
0.3-1.0 ms, mean 0.5 ms), growing with context.
