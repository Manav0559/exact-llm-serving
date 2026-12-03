# Evidence index

One line per experiment: what was tested, the key measured number, and the decision. All GPU runs used a
Tesla T4 (Colab for r1-r6, Kaggle from r7 onward) with torch 2.12.0+cu126 and transformers 5.15.1.
Kaggle runs are development measurements; the official practice numbers come from a Colab run of the
ship commit (tag `final-2dec-b`).

## Exactness (what keeps every token identical)

| File | Tested | Result | Decision |
|---|---|---|---|
| `runs/colab-r1` (local) | Batching, last-row logits, other chunk sizes vs the batch-1 oracle | batch 8 flipped a token; last-row logits differ in bits | every forward keeps the oracle's shape |
| `r5_overlap_and_logits.md` | Decode and chunk on two streams; the two final-logits conventions | 0 diffs, but only 3-5 ms saved per round; conventions differ in bits | overlap rejected; `TC_FINAL_LOGITS` switch |
| `r20_logits.md` | Token flips between conventions, 300 prompts x 64 tokens | 0 differing sequences | default "all"; negligible risk |
| `r22_robust.md` | Six adversarial traces at the envelope limits + 20 stress traces | all exact, guards pass, peak 6.9 GB, max 30 s | engine robust |
| `r19_ship.md` | Ship commit: partial graphs (124 cases), practice, stress seeds 5-6 | all exact | engine frozen |

## Speed mechanisms (adopted)

| File | Mechanism | Measured | Decision |
|---|---|---|---|
| `runs/colab-r2`, `r6_*` | Lean forward + CUDA graphs | decode 36 -> ~20 ms | adopted (base design) |
| `runs/colab-r3` | Skip logits of non-final chunks | chunk 30.5 -> 28.1 ms | adopted |
| `runs/colab-r4` | Exact prefix reuse | Burst +~9% | adopted |
| `r7_profile.md` | Kernel profile | non-GEMM ~25% of each forward; decode attention runs math SDPA | led to r8, r10 |
| `r8_dec_attn.md`, `r8_ab_end_to_end.md` | Cached decode attention | decode -11.5%; stress +1.19 Burst / +0.67 Pressure | adopted |
| `r10_r11_fused_partial.md`, `r14_fused_ab.md` | Fused RMSNorm / RoPE / SiLU*mul | decode -7%, prefill -11%; stress +1.17 / +1.52 | adopted |
| `r13_partial_ab.md`, `r17_final_check.md` | Graphs for partial final chunks (2-63) | short first chunk ~36 -> ~23 ms; end-to-end neutral | adopted |
| `r15_kvbuf.md` | In-place KV append | decode -1.1% | adopted |
| `r16_final_confirmation.md` | Final engine vs before 2 Dec, stress seeds 3-4 | ~19.6 / ~19.5 vs ~16.8 / ~16.1 (Colab-like CPU VM) | confirmed |

## Evaluated and rejected

| File | Idea | Why rejected |
|---|---|---|
| `r9_chunk_kv.md` | Cached expanded K/V for masked chunks | exact but no gain (171.4 -> 171.0 ms) |
| `r20_sched_sim.md` (+ PROCESS_LOG 30 Nov, 1 Dec) | Deadline, round-plus, SlackMax, RoundSlack, Incumbent schedulers | each trades Pressure for Burst; round order best on both machine models |
| `r21_idle.md` | Host run-ahead (launch the next forward before reading the token) | GPU idle only 0.7% |
| `../02_analysis/reports/Exact LLM serving levers.md` | Speculative decoding, batch-invariant kernels, megakernels, static padded KV, torch.compile, L2 persistence, MPS | not bit-identical to the oracle, or not available on sm_75 |

## Contingencies (ready, off by default)

| File | Switch | Status |
|---|---|---|
| `r20_logits.md` | `TC_FINAL_LOGITS=last` (oracle with logits_to_keep=1) | exact on stress with last-row graph runners |
| `r23_follow.md` | `TC_FOLLOW=1` (repeated prompt re-sends the earlier request's tokens) | exact with the final engine; enable only if the organizers allow it |

## Research: exact batched decode (in progress, not in the shipped engine)

| File | Tested | Result | Decision |
|---|---|---|---|
| `r25_exact_batched_decode_plan.md` | Plan + Stage 0: which cuBLAS kernels the oracle's M=1 Linears run | gemv2T (q/o/gate/up), gemvx (k/v/down/lm_head) | proceed to Stage 1 |
| `r26_fprev_stage1.md`, `fprev/merges_*.json` | FPRev order recovery on the T4 (k_proj gemvx, q_proj gemv2T) | both orders reproduced bit-exact on ~1e6 rows each; bias added after the root in fp32 | Stage 1 pass -> Stage 2 (batched Triton kernels) |
| `r27_fprev_stage2_all_shapes.md` | Order recovery for every decode Linear (o, gate/up, down K=8960, lm_head) + final-engine profile | all exact on ~0.3-1e6 rows each: gemv2T:16:512 (q/o/gate/up), gemvx:32 (k/v/down), gemvx:8 (lm_head); decode 17.7 ms of which GEMM 14.7 | batched kernels on the real weights next |
| `r28_batched_gemv_t4.md` | Batched Triton GEMV (B=8) vs F.linear on real weights, layers 0 and 14 | 0/20000 diff rows for every Linear with its measured family; 1.82x faster per layer (8x cuBLAS 3.79 -> 2.08 ms) | tune launch config (order-preserving), then Stage 3 integration |

## Machine sensitivity

`r8_ab_end_to_end.md`, `r16_final_confirmation.md`: the reference engine is CPU-bound, ours is GPU-bound,
so the same code scores ~1.9-2.1x on a Colab-like CPU and ~1.5-1.7x (before 2 Dec's speed-ups) on a
faster-CPU VM. Expected latency points: ~35-39 of 40 depending on the judge machine.
