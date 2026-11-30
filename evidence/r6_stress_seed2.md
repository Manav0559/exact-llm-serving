# T4 round 6 (1 Dec 2026, code a9edfcb): stress seed 2, `round` vs `round+follow`

`python tools/stress.py --traces 10 --seed 2 --policies round,round+follow` on a Colab T4.
Per trace: Transformers oracle, one baseline replay (shared), one optimized replay per policy.
Columns: trace, policy (r = round, f = round+follow), family, n, exact opt, exact base, ratio, score,
guards ok, wall s (base/opt), peak MiB, selftest, prefix chunks reused, full-prompt hits, follower tokens.

```
0 r b  1 1 1 1.383 13.83 true 2.5/1.4   3181   ok  0 0   0
0 f b  1 1 1 1.414 14.14 true 2.5/1.4   3181   ok  0 0   0
1 r p 14 1 1 2.559 20    true 17/7.9    3280.2 ok  3 2   0
1 f p 14 1 1 2.633 20    true 17/6.8    3310.6 ok  1 0  48
2 r b 23 1 1 2.338 20    true 33.1/16.1 3479.7 ok 19 5   0
2 f b 23 1 1 2.512 20    true 33.1/14   3563   ok  7 0 109
3 r p 23 1 1 2.433 20    true 37.9/18.1 3451.3 ok 20 4   0
3 f p 23 1 1 2.356 20    true 37.9/15.6 3523.1 ok  9 0 120
4 r b  6 1 1 1.888 18.88 true 8.4/4.4   3173.4 ok  1 1   0
4 f b  6 1 1 2.578 20    true 8.4/3.4   3168.5 ok  0 0  42
5 r p  7 1 1 1.875 18.75 true 9/4.8     3367.1 ok  0 0   0
5 f p  7 1 1 1.887 18.87 true 9/4.7     3367.1 ok  0 0   0
6 r b  4 1 1 1.653 16.53 true 5.6/3     3201.6 ok  1 0   0
6 f b  4 1 1 1.537 15.37 true 5.6/3.1   3201.6 ok  1 0   0
7 r p 17 1 1 2.43  20    true 25.5/12.7 3174   ok  9 4   0
7 f p 17 1 1 2.728 20    true 25.5/8.7  3190.7 ok  0 0 189
8 r b 16 1 1 2.358 20    true 26.6/13   3327.8 ok  3 3   0
8 f b 16 1 1 3.132 20    true 26.6/10.1 3382.4 ok  0 0 143
9 r p 23 1 1 2.4   20    true 31.1/15.3 3358.7 ok  5 5   0
9 f p 23 1 1 2.41  20    true 31.1/13.1 3436.7 ok  0 0 120
TCST_SUMMARY round burst mean_score 17.85 n 5
TCST_SUMMARY round pressure mean_score 19.75 n 5
TCST_SUMMARY round+follow burst mean_score 17.9 n 5
TCST_SUMMARY round+follow pressure mean_score 19.77 n 5
```

Reading:
- 20/20 optimized replays and all baselines exact; all guards pass; HEAD verified on the T4 in default mode.
- Follower mode is exact on the T4 (up to 189 re-emitted tokens per trace) and shortens replays
  (e.g. t7 12.7 -> 8.7 s), but most traces with repeats were already at the 2x cap, so the score gain
  is small here (+0.05 Burst, +0.02 Pressure). t4 rises 18.88 -> 20. t6 (no repeats, 0 follower tokens)
  moves 16.5 -> 15.4: run-to-run noise.
- Limit: t0 is a single 1-request Burst trace; its TTFT is pure prefill, and an exact 128-token chunk
  is 28 ms vs the reference path's 40 ms, so ~1.4x is the ceiling for such a trace.
