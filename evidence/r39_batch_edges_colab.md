# r39: T4 edge cases for exact batched decode (Colab T4, 6 Dec)

Code: ship engine final-3dec-b + `probes/batch_edges.py` (commit 594290a). Colab T4 (15360 MiB), stack as pinned:
torch 2.12.0+cu126, transformers 5.15.1, triton 3.7.0. Notebook built with `tools/make_colab.py`
(`--no-main --no-probe`), run once; runtime deleted afterwards.

## Edge cases (`probes/batch_edges.py`)

| case | what it stresses | exact (opt / base) | ratio | score | guards | peak MiB | batched rounds |
|---|---|---|---|---|---|---|---|
| flip23 | decoder count flips 2 <-> 3+ every few steps | 1.0 / 1.0 | 4.286 | 20 | pass / pass | 4775 | 24 |
| max_ctx8 | 8 decoders, 768-token prompts, 64 outputs | 1.0 / 1.0 | 2.211 | 20 | pass / pass | 7040 | 81 |
| prefix_batch | 12 requests sharing a 512-token prefix | 1.0 / 1.0 | 4.187 | 20 | pass / pass | 6680 | 67 |
| grow_small | KV_GROW = DEC_ATTN_GROW = 1 (growth on almost every step) | 1.0 / 1.0 | 3.551 | 20 | pass / pass | 5849 | 52 |
| follow_batch | TC_FOLLOW=1 with repeated prompts (288 follower tokens) | 1.0 / 1.0 | 4.109 | 20 | pass / pass | 5005 | 42 |
| last_logits | TC_FINAL_LOGITS=last, oracle switched too | 1.0 / 1.0 | 3.464 | 20 | pass / pass | 6620 | 64 |

Executor `fast/batch`, self-test `ok` in every case.

## Stress seed 16 (`tools/stress.py --traces 10 --seed 16`)

Mean score 20.0 for Burst (5 traces) and Pressure (5 traces). The notebook kept the last 15 output lines, so
per-trace lines survive for traces 3-9: all exact (1.0 / 1.0), both guards pass, ratios 2.28-4.01, peak
4800-6162 MiB, self-test ok.

## Verdict

No mismatch, no guard failure, no fallback in any edge case. Ship engine unchanged.
CPU side of the same hunt: `tools/fuzz_cpu.py` (branch edge-fuzz), 19,952 cases, 0 mismatches.
