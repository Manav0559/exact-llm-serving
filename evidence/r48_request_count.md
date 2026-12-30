# r48: how the gain changes with the number of requests (Kaggle T4, 31 Dec)

Engine: main d6eb0f0. Script: `tools/concurrency.py`, 3 trials, baseline and optimized in turn, medians. Raw data:
`r48_request_count/concurrency.json`. At most 8 requests are active, so with 10 and 12 the others wait in the queue. No two
prompts share their first 128 tokens, so prefix reuse plays no part.

Exactness: 240/240 requests of the optimized engine and 240/240 of the baseline equal the oracle.

## Test A: all requests at time 0 (256 prompt tokens, 32 output tokens)

| Requests | p95 first token, baseline -> optimized (ms) | Ratio | p95 worst gap, baseline -> optimized (ms) | Ratio |
|---|---|---|---|---|
| 4 | 679 -> 413 | 1.64x | 164 -> 88 | 1.86x |
| 6 | 1419 -> 706 | 2.01x | 207 -> 88 | 2.35x |
| 8 | 2416 -> 1055 | 2.29x | 275 -> 101 | 2.73x |
| 10 | 7965 -> 2621 | 3.04x | 291 -> 101 | 2.90x |
| 12 | 9123 -> 2946 | 3.10x | 297 -> 99 | 3.00x |

## Test B: four running replies (128 prompt, 48 output), then 768-token prompts (16 output)

The gap is measured on the four running replies. With 4 requests there are no long prompts, so that row is only a reference.

| Requests | p95 first token, baseline -> optimized (ms) | Ratio | p95 worst gap, baseline -> optimized (ms) | Ratio |
|---|---|---|---|---|
| 4 | 356 -> 219 | 1.63x | 143 -> 90 | 1.60x |
| 6 | 2306 -> 877 | 2.63x | 208 -> 93 | 2.23x |
| 8 | 5291 -> 1870 | 2.83x | 279 -> 97 | 2.89x |
| 10 | 8272 -> 2844 | 2.91x | 295 -> 94 | 3.13x |
| 12 | 10893 -> 3824 | 2.85x | 309 -> 109 | 2.84x |

## Reading

- The prediction written before the run, "every point above 2x", was wrong: 4 requests stay below it. Before the last of 4
  requests gets its first token, 8 prompt chunks are read, and prompts are never batched.
- From 8 to 10 requests in test A the first-token time jumps in both versions, because requests must wait for a free slot.
- The gap of the optimized engine stays at 88-109 ms, while the baseline's grows from 143 to 309 ms.
- Limits: one machine, three trials, fixed lengths. Single trials vary (test B, 12 requests: gap ratio 2.17-3.34x), and
  ratios depend on the machine, so they should not be compared with `../results/`.
