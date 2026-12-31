# r44: self-test time budget and out-of-memory cleanup (Colab T4, 7 Dec)

Change (branch selftest-budget, bd202d2): the warmup self-test tries its fallback tiers for at most 240 s after the
first tier (env `TC_SELFTEST_BUDGET_S`), then uses the Transformers path ("solo", the reference computation); after an
OutOfMemoryError it drops captured segment graphs before the next tier. The first tier always runs, so a passing
warmup is unchanged. Reason: 32 tiers had no total limit; at T4 timings (first tier 32 s, later ~10 s, r41) a full
cascade is ~350 s plus model load against a 600 s start limit (not stated in the kit), and failed tiers
kept their graph memory.

T4 (Colab, pinned stack, code c14de1f, `probes/selftest_budget.py` + stress seed 21), run once. Each case: fresh
self-test cache, then an exact replay of one Pressure envelope trace (11 requests) against the GPU oracle.

| case | executor chosen | self-test result | warmup | exact |
|---|---|---|---|---|
| normal | fast/batch | ok | 30.9 s | yes |
| tier 1 fails (injected), budget 0 | solo | fast/batch=fail:injected; budget:0s; using solo | 0.6 s | yes |
| tier 1 OutOfMemoryError (injected) | fast/batch/nobatch | fast/batch=fail:error:OutOfMemoryError; using fast/batch/nobatch | 15.7 s | yes |

Stress seed 21: 10/10 traces exact (opt and base), both guards pass on all, mean Burst 19.85, Pressure 20.0.
CPU: full tests/test_engine.py passes, with two new tests (budget -> solo; OOM -> graphs freed, next tier).

No timed cost (warmup is outside the replay), passing path unchanged, failure paths exact. Verdict: adopt.
Tag final-7dec-a.

Later change (30 Dec): the default budget is 50 s instead of 240 s, to keep warmup under 90 s. The kit sets no
warmup limit; its 90 s limit is for the timed replay. Only the constant changed, and it is read only after a tier has
failed, so a passing warmup is the same. Checked with the CPU tests; not run again on a T4.
