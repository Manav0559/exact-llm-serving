# Evidence index

One line per experiment: what was tested, the key measured number, and the decision. All GPU runs used a
Tesla T4 (Colab for r1-r6, Kaggle from r7 onward) with torch 2.12.0+cu126 and transformers 5.15.1.
Kaggle runs are development measurements; the official practice numbers come from a Colab run of the
ship commit (tag `final-7dec-a`; earlier ship tags: `final-3dec-c`, `final-3dec-b`, `final-3dec`, `final-2dec-b`).

## Exactness (what keeps every token identical)

| File | Tested | Result | Decision |
|---|---|---|---|
| `runs/colab-r1` (local) | Batching, last-row logits, other chunk sizes vs the batch-1 oracle | batch 8 flipped a token; last-row logits differ in bits | every forward keeps the oracle's shape |
| `r5_overlap_and_logits.md` | Decode and chunk on two streams; the two final-logits conventions | 0 diffs, but only 3-5 ms saved per round; conventions differ in bits | overlap rejected; `TC_FINAL_LOGITS` switch |
| `r20_logits.md` | Token flips between conventions, 300 prompts x 64 tokens | 0 differing sequences | default "all"; negligible risk |
| `r22_robust.md` | Six adversarial traces at the envelope limits + 20 stress traces | all exact, guards pass, peak 6.9 GB, max 30 s | engine robust |
| `r19_ship.md` | Ship commit: partial graphs (124 cases), practice, stress seeds 5-6 | all exact | engine frozen |
| `r32_final_reverify_batch_default.md` | Ship `final-3dec` defaults on a fresh T4: batched check, first_hit (sparse + dense, 90 batched rounds), practice x3, stress seeds 12-13 | all exact, every guard passes, selftest ok on fast/batch; seeds Burst 20.0 / 19.87, Pressure 19.45 / 18.95 | ship |
| `r38_ship_on_kaggle.md` | Ship final-3dec-b on a Kaggle T4: batched check, 6 edge cases, dense first_hit, stress seeds 14-15 | 26/26 exact, 0 guard failures, fast/batch + selftest ok; seeds Burst 20.0 / 19.93, Pressure 20.0 / 20.0 | exact on a second machine type |
| `r39_batch_edges_colab.md` | Colab T4: 6 batched-decode edge cases (decoder-count flips, 8 at max context, shared prefixes, buffer growth every step, follower mode, last-row logits) + stress seed 16 | all exact, 0 guard failures, fast/batch + selftest ok; seed 16 mean score 20.0 both families | exact on the newest path's edges |
| `r40_replay_leak_seed17.md` | Colab T4: 30 back-to-back replays in one process (fresh engine each) + stress seed 17 | 30/30 exact, 0 engines alive, tensor and CUDA memory growth 0; seed 17: 10/10 exact, guards pass, mean 20.0 both families | no state survives a replay |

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

| `r25`-`r32` (below) | Exact batched decode (`TC_BATCH=3`) | round 1.26-1.75x faster than B singles (B=3-8), bit-exact; stress Burst +0.55 (seed 2), Pressure +1.17 (seed 3); practice ~3.5x Burst / ~3.2x Pressure (was ~1.9-2.1x / ~1.8-2.4x) | adopted; ship tag `final-3dec` |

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
| `r33_batched_append_decision.md` | branch `batched-append` (in-graph cache appends; B8 round 2.81x) | exact on the T4; <= 0.06 points on judge-machine models, so parked |
| `r20_logits.md` | `TC_FINAL_LOGITS=last` (oracle with logits_to_keep=1) | exact on stress with last-row graph runners |
| `r23_follow.md` | `TC_FOLLOW=1` (repeated prompt re-sends the earlier request's tokens) | exact with the final engine; enable only if the organizers allow it |

## Exact batched decode: how it was built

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
| `r29_batched_gemv_b1_lmhead.md` | Batched GEMV incl. lm_head; B=1 cost | 0 diff rows; B=8 1.2-2.1x faster than 8x cuBLAS, lm_head 3.67x; B=1 ~3x slower | batch only at B >= threshold |
| `r29_sim_batched_decode.md` | Scheduler simulation of a batched round (`tools/diag_traces.py`) | threshold 3 ~+1 point (Colab-like), ~+4.7 (fast CPU); high thresholds hurt Pressure (mode switches) | threshold 3 |
| `r30_stage3_batched_decode_t4.md` | Stage 3 engine integration on the T4 (eager round) | exact (720 rows, 0 diffs) but 0.41-0.90x of graph singles (launch-bound) | graph-capture the round |
| `r31_batched_decode_stress_ab.md` | Graph segments per B, tuned launch configs (114 configs, all exact), q/K/V row prep in graph; stress A/B seeds 2 and 3 | round B3 1.30x, B4 1.46x, B6 1.87x, B8 1.50x; seed 2 Burst 18.10 -> 18.65; seed 3 Pressure 18.83 -> 20.0; 40/40 replays exact, all guards pass, no fallback | adopted as default (`TC_BATCH=3`) |
| `r33_batched_append_t4.md` | (raw T4 data behind `r33_batched_append_decision.md`) Branch batched-append: per-row KV/attention appends written inside the graphs (pointer-table Triton kernel); profile; stress A/B seeds 2/3 vs final-3dec | exact (both AV modes); B=8 round 81 -> 52 ms, host time halved; 40/40 exact, ratios up 16/19, scores capped; fast-CPU sim +0.05 (`batchedtab:` policy) | parked (pre-registered gate 4 needs >= +0.5) |
| `r34_batch_stage1_exact.md` | Parked branch batch-stage1 (fp32 AV staging default) with no env vars | 720 rows 0 diffs, oracle 0/8, selftest ok; B=8 3.04x; dense first_hit exact | parked, ready if the judge CPU is much faster |
| `r35_pressure_gap_diagnosis.md` | Why some Pressure traces score < 20 (`stress.py --only --gaps`); repeat A/B on 3 borderline traces | run-to-run variance (r32's 1.48x/1.73x traces now 3.1x/4.0x); our worst gap = one heavy round + chunk; batch-stage1 -12% worst gap, no sub-cap in 18 replays | no change; final-3dec stays |
| `r36_official_notebook_rehearsal.md` | OFFICIAL_RUN.ipynb run end to end on a fresh Colab T4 (Run all; download cell replaced) | embedded code = final-3dec (102/102 files); Burst 3.16x (20), Pressure 3.80x (20), all exact, guards pass | ready for the user's official run |
| `r37_official_notebook_rehearsal_b.md` | Rebuilt OFFICIAL_RUN.ipynb (final-3dec-b) run end to end on a fresh T4 | embedded code = final-3dec-b (103/103); Burst 3.67x (20), Pressure 3.50x (20), all exact, guards pass | ready for the official run |
| `r41_selftest_coverage.md` | Warmup self-test also checks batched B=4..7 and a 768-token prompt + 64 decodes; T4 timing + stress seed 18 | self-test ok on T4 (32 s first, outside timed region); seed 18 10/10 exact, guards pass, 20.0 both families | ship final-3dec-c |
| `r42_official_notebook_rehearsal_c.md` | Rehearsal of OFFICIAL_RUN.ipynb rebuilt from final-3dec-c on a fresh Colab T4 | Burst 3.12x (20), Pressure 3.38x (20), all exact, guards pass; ablation ~1.03x | official notebook ready |
| `r43_stress_seeds19_20.md` | Stress seeds 19 and 20 (20 random traces) on final-3dec-c, Colab T4 | 20/20 exact (opt and base), guards pass; Burst 19.26/20.0, Pressure 20.0/20.0 | no change |
| `r44_selftest_budget.md` | Self-test time budget (240 s, then solo) and graph cleanup after OOM; injected failures on a Colab T4 | normal path unchanged (fast/batch, ok); budget->solo and OOM->next tier both exact; stress seed 21 10/10 exact, guards pass | adopt, tag final-7dec-a |
| `r45_official_notebook_rehearsal_7dec.md` | Rehearsal of OFFICIAL_RUN.ipynb rebuilt from final-7dec-a on a fresh Colab T4 | Burst 3.43x (20), Pressure 3.00x (20), all exact, guards pass | official notebook ready |
| `r46_live_check.md` | Live-check rehearsal (tools/live_check.py --baseline) on the ship code, Kaggle T4 | burst_mini p95 TTFT 87.9 vs 167.1 ms; pressure_mini worst gap 90.7 vs 231.2 ms; all optimized outputs exact | live check ready |
| `r47_single_ablations.md` | Single-mechanism ablations (TC_ABLATE=batch, prefix), both public workloads, 3 trials, Kaggle T4 | batch off: Burst p95 TTFT 2207 -> 3695 ms, Pressure gap 97 -> 170 ms; prefix off: Burst TTFT 2275 -> 2449 ms, Pressure gap 100.4 -> 94.8 ms; all exact | report evidence (controlled comparison) |
