# r41: wider warmup self-test (Colab T4, 6 Dec)

Change (branch selftest-cover, 92c317b): the bit-identity self-test that decides which executor tier runs now also
checks batched decode at B = 4, 5, 6, 7 (one step each; before: B = 3 and 8 only, although each B has its own
captured graph segments) and a 768-token prompt with 64 decodes (before: deepest context 370; a request can
reach 832, and KV buffer growth was not exercised). Raised by an independent audit (Copilot), verified in code.

CPU: tests 21/21; the new check catches an injected fault at B = 5 (`fail:batched:B5:row2`);
`tools/fuzz_cpu.py` 3,881 cases in 12 min, 0 failures (fallback tiers included).

T4 (Colab, pinned stack, code a7f6c9e, `probes/selftest_time.py` + stress seed 18), run once:

| check | result |
|---|---|
| self-test, fast/batch | ok, 32.1 s (first in process: includes Triton compile and graph capture) |
| self-test, fast/nobatch | ok, 9.5 s |
| first make_engine (warmup) | 14.5 s, selftest ok, executor fast/batch |
| stress seed 18 | 10/10 traces exact (opt and base), both guards pass, mean 20.0 Burst and Pressure; ratios 2.19-4.06 |

Warmup and load are outside the timed replay (kit/evaluation.md), so the extra seconds do not touch the score.
Verdict: adopt (more paths guarded, no timed cost, exact everywhere). Tag final-3dec-c.
