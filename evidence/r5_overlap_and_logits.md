# T4 round 5 (raw lines: evidence/r5_probes.log) (1 Dec 2026, code 115bc8c / eac6b47): overlap probe + final-logits convention probe

GPU: Tesla T4, 585 MHz idle SM clock, 1590 MHz max, 70 W power limit. Pinned stack verified.

## 1. Decode || prefill-chunk overlap (`probes/overlap_check.py`)
One 128-token chunk on stream S1 (graph runner L=128) with k single-request decodes on stream S2 (graph
runner L=1); each request keeps its own oracle-shaped forward. Varied: k in 1-4, launch order,
S2 high priority or not, host jitter; 12 repetitions x 6 rounds.

**Bit-identity: 192/192 decode logit rows identical, 12/12 chunk runs with identical KV (all layers)
and identical final-chunk logits.**

Round time (median ms, k decodes + 1 chunk, ctx 140-1068):

| k | sequential | overlapped | overlapped, decode stream high priority | decodes launched first, high priority |
|---|---|---|---|---|
| 1 | 46.2 | 42.2 | 42.2 | 45.0 |
| 2 | 66.9 | 62.1 | 62.6 | 64.1 |
| 3 | 85.6 | 82.1 | 81.5 | 80.6 |
| 4 | 107.5 | 104.5 | 104.1 | 103.3 |

Solo: chunk 27.6 ms, decode 20.5 ms.

Reading: overlap saves only 3-5 ms per round (4-9%). Both kernels compete for T4 memory bandwidth (a
128-row chunk is near the T4's compute/bandwidth ridge, not clearly compute-bound), which matches the
3-7% plain-stream overlap reported by POD-Attention. Diagnosis (tools/diag_traces.py) shows the weak
traces need ~20-25% shorter rounds to reach 2x, so **overlap is rejected**: small gain, plus a known
hazard (CUDA graphs captured on PyTorch's shared capture stream share one cuBLAS workspace; concurrent
replay would need per-runner capture streams).

## 2. Final-chunk logits convention (`probes/final_logits_check.py`)
The judge's oracle may compute a prefill forward's logits with the default call (lm_head on all rows)
or with `logits_to_keep=1` (last row only, as `generate()` does). 32 random prompts, lengths 2-768:

- Last-row logits **bitwise different in 30/32** prompts (fp16 GEMM with M=L rows vs M=1 row; the
  2 equal cases are prompts whose final chunk has 1 token, where both are the same M=1 GEMM).
- First token different in **0/32**; whole 16-token greedy sequences different in **0/32**.
  So the convention only matters on near-ties, but it can matter.
- Engine with `TC_FINAL_LOGITS=last`: warmup selftest **ok**, **15/15 requests exact** against an
  oracle using the same convention (mixed lengths 1-768, a repeated prompt, arrivals 0-200 ms).

Decision: default stays `all` (the default Transformers call). If the organizers say the oracle uses
`logits_to_keep=1`, change the default in `twoclocks/model.py: final_logits_mode` (the judge sets no
env vars), rerun the tests, commit, and regenerate `results/practice.json` from that commit. A 4-token
canary is unlikely to settle it: the first token differed in 0/32 prompts.
