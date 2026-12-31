# Evidence index

One row per note: what was tested, the key number, the decision. The official results are in `../results/`
(Colab T4); the notes here are development measurements that led to the design.

Reading order for the main ideas: r5 (why shapes matter), r7 (where the time goes), r8 and r10 (faster identical
forwards), r25 to r32 (batched decode), r47 (what each mechanism contributes).

- Machines: r5-r6 Colab, r7-r24 Kaggle, r26-r37, r39-r45 and r49 Colab, r38, r46-r48 and r51 Kaggle. All Tesla T4 with torch
  2.12.0+cu126 and transformers 5.15.1. `r20_sched_sim`, `r29_sim_batched_decode`, `r25` and `r50` are CPU-only studies.
- Ship tags, oldest first: `final-2dec`, `final-2dec-b`, `final-3dec`, `final-3dec-b`, `final-3dec-c`, `final-7dec-a`.
- Sources named in the notes but not in this repository: `runs/` (raw logs of single runs; the first four Colab runs
  are cited below as colab-r1 to colab-r4), `PROCESS_LOG`, `06_colab/` (notebooks), and `tools/fuzz_cpu.py` (on branch
  `edge-fuzz`).

## Exactness

| Note | Tested | Result | Decision |
|---|---|---|---|
| colab-r1 (`probes/smoke.py`) | Stock batching, last-row logits and other chunk sizes against the one-request oracle | batch 8 flipped a token; last-row logits differ in bits | every forward keeps the oracle's shape |
| [r5_overlap_and_logits](r5_overlap_and_logits.md) (raw: [r5_probes.log](r5_probes.log)) | Decode and chunk on two streams; the two final-logits conventions | 0 diffs, but only 3-5 ms saved per round; conventions differ in bits | overlap rejected; `TC_FINAL_LOGITS` switch |
| [r20_logits](r20_logits.md) | Token flips between the conventions, 300 prompts x 64 tokens | 0 differing sequences | default "all" |
| [r22_robust](r22_robust.md) | Six edge-case traces at the input bounds + 20 stress traces (before batched decode) | all exact, guards pass, peak 6.9 GB, longest replay 30 s | engine robust |
| [r38_ship_on_kaggle](r38_ship_on_kaggle.md) | Ship code `final-3dec-b` on a Kaggle T4: batched check, the six edge cases, stress | 26/26 replays exact, 0 guard failures | exact on a second machine type |
| [r39_batch_edges_colab](r39_batch_edges_colab.md) | Six edge cases for batched decode (decoder count flips, 8 at maximum context, shared prefixes, buffer growth, follower mode, last-row logits) | all exact, 0 guard failures | exact on the newest path's edges |
| [r40_replay_leak_seed17](r40_replay_leak_seed17.md) | 30 replays in one process, a fresh engine each | 30/30 exact, 0 engines alive, tensor and CUDA memory growth 0 | no state survives a replay |
| [r41_selftest_coverage](r41_selftest_coverage.md) | Warmup self-test extended to B = 4..7 and a 768-token prompt + 64 decodes | ok on the T4 (32 s, outside the timed replay) | adopted, `final-3dec-c` |
| [r44_selftest_budget](r44_selftest_budget.md) | Self-test time budget (240 s, 50 s since 30 Dec, then the Transformers path) and graph cleanup after out-of-memory, with injected failures | normal path unchanged; both failure paths exact | adopted, `final-7dec-a` |
| [r51_official_canary](r51_official_canary.md) (data: `r51_official_canary/`) | The organisers' four reference tokens, one request and 8 copies | all versions match | no change |

### Stress seeds

`tools/stress.py`, 10 random traces per seed at the official input bounds. Every replay below was exact and passed
the guards. Seeds 2-11 ran without batched decode, 12-21 with it (seeds 2 and 3 were repeated with it in r31).

| Seeds | Note |
|---|---|
| 2 | [r6_stress_seed2](r6_stress_seed2.md) (default order and follower mode); later A/Bs in r8, r13, r14, r31, r33 |
| 3, 4 | [r16_final_confirmation](r16_final_confirmation.md); seed 3 again in r31, r33 |
| 5, 6 | [r19_ship](r19_ship.md) |
| 7 | [r20_logits](r20_logits.md) (last-row logits convention) |
| 8, 9 | [r22_robust](r22_robust.md) |
| 10, 11 | [r24_seeds](r24_seeds.md) |
| 12, 13 | [r32_final_reverify_batch_default](r32_final_reverify_batch_default.md); Pressure traces again in r35 |
| 14, 15 | [r38_ship_on_kaggle](r38_ship_on_kaggle.md) |
| 16 / 17 / 18 | [r39](r39_batch_edges_colab.md) / [r40](r40_replay_leak_seed17.md) / [r41](r41_selftest_coverage.md) |
| 19, 20 | [r43_stress_seeds19_20](r43_stress_seeds19_20.md) |
| 21 | [r44_selftest_budget](r44_selftest_budget.md) |

## Adopted speed mechanisms

| Note | Mechanism | Measured | Decision |
|---|---|---|---|
| colab-r2 (`probes/lean_check.py`) | Lean forward + CUDA graphs | decode 36 -> ~20 ms | adopted (base design) |
| colab-r3 | Skip the logits of non-final chunks | chunk 30.5 -> 28.1 ms | adopted |
| colab-r4 | Exact prefix reuse | Burst +~9% | adopted |
| [r7_profile](r7_profile.md) | Kernel profile | non-GEMM ~25% of each forward; decode attention runs the math SDPA path | led to r8 and r10 |
| [r8_dec_attn](r8_dec_attn.md), [r8_ab_end_to_end](r8_ab_end_to_end.md) | Cached decode attention | decode -11.5%; stress +1.19 Burst / +0.67 Pressure | adopted |
| [r10_r11_fused_partial](r10_r11_fused_partial.md), [r14_fused_ab](r14_fused_ab.md) | Fused RMSNorm / RoPE / SiLU*mul | decode -7%, prefill -11%; stress +1.17 / +1.52 | adopted |
| [r10_r11_fused_partial](r10_r11_fused_partial.md), [r13_partial_ab](r13_partial_ab.md), [r17_final_check](r17_final_check.md) | Graphs for short final chunks | short first chunk ~36 -> ~23 ms; end-to-end neutral | adopted for 2-63 tokens (r17; r13 had kept only 2-31) |
| [r15_kvbuf](r15_kvbuf.md) | In-place KV append | decode -1.1% | adopted |
| [r31_batched_decode_stress_ab](r31_batched_decode_stress_ab.md), [r32](r32_final_reverify_batch_default.md) | Exact batched decode (`TC_BATCH=3`), details below | round 1.26-1.75x faster than B single decodes for B = 3-8 (r32); stress Burst +0.55 (seed 2), Pressure +1.17 (seed 3) | adopted, `final-3dec` |
| [r47_single_ablations](r47_single_ablations.md) (data: `r47_single_ablations/`) | Batched decode off, prefix reuse off, one at a time (Kaggle) | batching off: Burst p95 TTFT 2207 -> 3695 ms, Pressure gap 97 -> 170 ms; prefix off: Burst TTFT 2275 -> 2449 ms, Pressure gap 100.4 -> 94.8 ms | repeated on the Colab T4 in `../results/abl_batch/`, `../results/abl_prefix/` |

## Exact batched decode, step by step

| Note | Tested | Result | Decision |
|---|---|---|---|
| [r25_exact_batched_decode_plan](r25_exact_batched_decode_plan.md) | Plan; which cuBLAS kernels the oracle's one-row Linears run | gemv2T (q/o/gate/up), gemvx (k/v/down/lm_head) | go to stage 1 |
| [r26_fprev_stage1](r26_fprev_stage1.md) (data: `fprev/merges_*.json`) | Recover the summation order of k_proj and q_proj | both reproduced bit for bit on ~1e6 rows each; bias added after the sum in fp32 | go to stage 2 |
| [r27_fprev_stage2_all_shapes](r27_fprev_stage2_all_shapes.md) | The same for every decode Linear; profile of the engine at that time | all exact on ~0.3-1e6 rows each; decode 17.7 ms, of which GEMM 14.7 | build batched kernels |
| [r28_batched_gemv_t4](r28_batched_gemv_t4.md) | First batched GEMV kernels on real weights, both families per Linear | 0 of 20,000 rows differ with the recovered family; 1.82x faster per layer at B = 8 | superseded by r29 |
| [r29_batched_gemv_b1_lmhead](r29_batched_gemv_b1_lmhead.md) | One family per Linear, lm_head, cost at B = 1 | 0 differing rows; B = 8 1.2-2.1x faster than 8 cuBLAS calls, lm_head 3.67x; B = 1 ~3x slower | batch only above a threshold |
| [r29_sim_batched_decode](r29_sim_batched_decode.md) | Simulation of the threshold | threshold 3: ~+1 point (Colab-like CPU), ~+4.7 (fast CPU); high thresholds hurt Pressure | threshold 3 |
| [r30_stage3_batched_decode_t4](r30_stage3_batched_decode_t4.md) | First engine integration, without graphs | exact (720 rows, 0 diffs) but only 0.41-0.90x the speed of single decodes | superseded by r31 |
| [r31_batched_decode_stress_ab](r31_batched_decode_stress_ab.md) | Graphs per B, tuned launch configurations; stress A/B on seeds 2 and 3 | round B3 1.30x, B4 1.46x, B6 1.87x, B8 1.50x; every replay exact, no fallback | on by default |
| [r32_final_reverify_batch_default](r32_final_reverify_batch_default.md) | Full check of the new default on a fresh T4 | all exact, guards pass; practice ~3.5x Burst / ~3.2x Pressure (ratios of the trial means) | ship `final-3dec` |

## Evaluated and not adopted

| Note | Idea | Why not |
|---|---|---|
| [r5_overlap_and_logits](r5_overlap_and_logits.md) | Decode and prefill chunk on two CUDA streams | exact, only 3-5 ms saved per round |
| [r9_chunk_kv](r9_chunk_kv.md) | Cached expanded K/V for prefill chunks | exact, no gain (171.4 -> 171.0 ms) |
| [r20_sched_sim](r20_sched_sim.md) | Deadline, RoundSlack and Incumbent schedulers | none is better on both tests, which was the rule for adopting one. RoundSlack (both machine models) and deadline:150 (fast CPU) have a slightly higher average, by about 0.1 points or less |
| [r50_weighted_goal](r50_weighted_goal.md) | Orders for the goal 0.25 x first-token time + 0.75 x longest pause | shipped order within 4% of the best relative to the baseline, but not best in milliseconds on Pressure |
| [r21_idle](r21_idle.md) | Launch the next forward before reading the token | GPU idle was only 0.7% (2 Dec, before batched decode; batched rounds leave more idle time, see r32) |
| [r33_batched_append_decision](r33_batched_append_decision.md), data in [r33_batched_append_t4](r33_batched_append_t4.md) | Cache appends inside the graphs (branch `batched-append`) | exact, B = 8 round 81 -> 52 ms, ratios up on 17 of 19 batching traces, but at most 0.06 points on the judge-machine models |
| [r34_batch_stage1_exact](r34_batch_stage1_exact.md) | The same plus fp32 staging (branch `batch-stage1`) | exact, B = 8 3.04x; parked for the same reason |
| literature study (not in this repository) | Speculative decoding, batch-invariant kernels, megakernels, static padded KV, torch.compile, L2 persistence, MPS | not bit-identical to the oracle, or not available on the T4 (sm_75) |

Ready but off by default: `TC_FINAL_LOGITS=last` ([r20_logits](r20_logits.md)) and follower mode `TC_FOLLOW=1`
([r23_follow](r23_follow.md), all exact; enable only if the organizers allow it).

## Whole-engine runs

| Note | Run | Result | Status |
|---|---|---|---|
| [r6_practice_and_ab](r6_practice_and_ab.md) | Practice on 1 Dec, and an A/B against the frozen commit | Burst 1.97x, Pressure 2.36x; the T4 slows ~5% under sustained load | superseded |
| [r8_ab_end_to_end](r8_ab_end_to_end.md) | Practice on a faster-CPU Kaggle VM | Burst 1.69x, Pressure 1.53x: the reference engine is CPU-bound and ours was GPU-bound, so ratios depend on the machine | before batched decode; large batched rounds are limited by the CPU too (r32) |
| [r16_final_confirmation](r16_final_confirmation.md) (data: `kaggle_practice_r16/`) | Practice, live check, stress before/after the 2 Dec speed-ups | Burst 2.09x, Pressure 1.90x | superseded by batched decode |
| [r17_final_check](r17_final_check.md) | First-time costs inside a replay, live check | worst 7.8 ms, then 5.6 ms | first-time check repeated in r32, r38 |
| [r19_ship](r19_ship.md) | Partial graphs (124 cases), practice | all exact; Burst 1.91x, Pressure 1.81x | superseded by r32 |
| [r35_pressure_gap_diagnosis](r35_pressure_gap_diagnosis.md) | Why two Pressure traces scored below the 2x cap in r32 | run-to-run variance: 1.48x and 1.73x became 3.1x and 4.0x on a repeat | no change |
| [r36](r36_official_notebook_rehearsal.md), [r37](r37_official_notebook_rehearsal_b.md), [r42](r42_official_notebook_rehearsal_c.md), [r45](r45_official_notebook_rehearsal_7dec.md) | Rehearsals of the official notebook for four ship tags | Burst 3.16x, 3.67x, 3.12x, 3.43x; Pressure 3.80x, 3.50x, 3.38x, 3.00x; all exact | superseded by `../results/` |
| [r46_live_check](r46_live_check.md) (data: `r46_live_check/`) | Live-check rehearsal | burst_mini p95 TTFT 235.4 -> 87.9 ms, pressure_mini worst gap 231.2 -> 90.7 ms, all exact | superseded by `../results/live/` |
| [r48_request_count](r48_request_count.md) (data: `r48_request_count/`) | 4, 6, 8, 10 and 12 requests, alone or joining four running replies (Kaggle) | 480/480 requests exact; first token 1.64x faster with 4 requests at once, 3.10x with 12 | documents the weak case, no change |
| [r49_repeat_29dec](r49_repeat_29dec.md) (data: `r49_repeat_29dec/`) | The official test repeated on another Colab T4 | Burst 3.31x, Pressure 3.36x, all exact | agrees with `../results/` |

## Which script made which note

| Script | Notes |
|---|---|
| `probes/batch_edges.py` | r39 |
| `probes/batched_decode_check.py` | r30, r31, r32, r33_batched_append_t4, r34, r38 |
| `probes/batched_gemv_check.py` | r28, r29_batched_gemv_b1_lmhead |
| `probes/batched_gemv_tune.py` | r30, r31 |
| `probes/batched_profile.py` | r32, r33_batched_append_t4 |
| `probes/chunk_kv_check.py` | r9 |
| `probes/dec_attn_check.py` | r8_dec_attn |
| `probes/edge_cases.py` | r22, r38 |
| `probes/final_logits_check.py`, `probes/overlap_check.py` | r5 |
| `probes/first_hit.py` | r14, r17, r20_logits, r30, r32, r34, r38 |
| `probes/fprev_gemv.py` (output read by `tools/fprev_decode.py`), `tools/fprev_rebuild.py` | r26, r27 |
| `probes/fused_check.py`, `probes/fused_diag.py`, `probes/partial_chunk_sweep.py` | r10_r11 |
| `probes/idle_events.py` | r21 |
| `probes/kvbuf_check.py` | r15 |
| `probes/lean_check.py`, `probes/smoke.py` | first Colab runs (raw logs not in the repository) |
| `probes/logits_flip.py` | r20_logits |
| `probes/partial_verify.py` | r13, r19 |
| `probes/profile_forward.py` | r7, r25 (kernel names), r27 |
| `probes/selftest_budget.py` | r44 |
| `probes/selftest_time.py` | r41 |
| `tools/ablations.py`, `tools/ablation_figure.py` | r47, `../results/abl_*/`, `../results/figures/` |
| `tools/concurrency.py` | r48 |
| `tools/diag_traces.py` | r20_sched_sim, r29_sim_batched_decode, r33 |
| `tools/figures.py` | r16 (`kaggle_practice_r16/figures/`) |
| `tools/host_gaps.py` | r8_ab_end_to_end |
| `tools/live_check.py` | r8_dec_attn, r16, r17, r46, `../results/live/` |
| `tools/practice.py` | r6, r8_ab_end_to_end, r16, r19, r32, r36, r37, r42, r45, r49, `../results/` |
| `tools/replay_leak.py` | r40 |
| `tools/stress.py` | see "Stress seeds"; `--gaps` in r35, follower mode in r23 |
| `tools/kaggle_job.py`, `tools/make_colab.py`, `tools/run_many.py` | start the Kaggle and Colab runs |
| `tools/sim_policies.py` | early policy comparison, no note |
| `tools/check_results.py` | checks `../results/`, r49 |
| `tools/canary.py` | r51 |
| `tools/weighted_goal.py` | r50 |
