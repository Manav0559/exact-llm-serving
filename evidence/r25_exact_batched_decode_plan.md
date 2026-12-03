# Feasibility study: exact batched decode (reproduce cuBLAS M=1 summation order)

Status: Stage 0 done (no GPU). Shipped engine (tag final-2dec-b) untouched until Stage 3 passes.

## Why it could matter
Decode GEMVs are ~15 of ~17.5 ms per decode (weight-read bound). A kernel that reads each weight once for all
B active decoders while reproducing cuBLAS's per-row M=1 summation order would be bit-identical to the oracle
for every row, and a round of B decodes would cost ~one weight read instead of B. Expected gain: <= ~0.5-1
latency point on a Colab-like judge machine (already ~19.5/trace), up to ~+3-4 on a fast-CPU machine.
The problem statement lists "decode batch composition" as an allowed lever; exactness is the only constraint.

## Stage 0: which cuBLAS kernels the oracle's M=1 Linears run (T4, from evidence r7 micro.json)

| Linear (x28 layers) | out | cuBLAS kernel | grid x block |
|---|---|---|---|
| q_proj (+bias) | 1536 | gemv2T_kernel_val<int,int,half,half,half,float,128,16,4,4,false,true,...> | 192 x 128 |
| k_proj, v_proj (+bias) | 256 | internal::gemvx::kernel<int,int,half,half,half,float,false,true,true,false,7,...> | 64 x (32x4) |
| o_proj | 1536 | gemv2T_kernel_val<...,128,16,4,4,false,false,...> | 192 x 128 |
| gate_proj, up_proj | 8960 | gemv2T_kernel_val<...,false,false,...> | 1120 x 128 |
| down_proj (K=8960) | 1536 | internal::gemvx::kernel<half,...> | 384 x (32x4) |
| lm_head | 151936 | internal::gemvx::kernel<true,...> | 9496 x (8x16) |

Two kernel families to reverse-engineer: gemv2T_kernel_val and gemvx. Accumulator is fp32; an fp16 x fp16
product is exact in fp32, so FMA vs mul+add does not matter: only the summation order (and where bias /
beta is added) must be recovered.

## Method
FPRev (Xie et al., USENIX ATC '25, arXiv 2411.00442): black-box recovery of the summation tree using
swamping inputs. Apply per shape to F.linear at M=1 on the T4.

## Stages and kill rules
1. One GPU session, k_proj (1536->256 +bias): recover the order, implement it (Triton, explicit pairwise
   adds, FMA contraction off), compare against F.linear on ~1e6 random rows. Kill: no bit-exact match after
   two sessions -> record and stop.
2. All shapes incl. lm_head and bias. B=8 batched kernel must run no slower than ~2-3 single M=1 calls.
   RMSNorm mean over [B,1536] may differ from [1,1536]: test or keep per row. Attention stays per request.
3. Engine integration behind an off-by-default flag + own fallback tier + selftest coverage + same-machine A/B.
Deployment: Triton (already used by the fused kernels); no nvcc dependency.
