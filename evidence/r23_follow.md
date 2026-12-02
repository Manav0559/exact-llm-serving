# Round 23: follower mode on the final engine (Kaggle T4, 2 Dec 2026, code 696b0d3, --policies round+follow)

```
0 burst n 13 score 20.0 exact 1.0 guards True True follower_tokens 71
1 pressure n 10 score 20.0 exact 1.0 guards True True follower_tokens 65
2 burst n 6 score 17.75 exact 1.0 guards True True follower_tokens 4
3 pressure n 23 score 20.0 exact 1.0 guards True True follower_tokens 153
4 burst n 19 score 20.0 exact 1.0 guards True True follower_tokens 128
5 pressure n 22 score 18.28 exact 1.0 guards True True follower_tokens 85
6 burst n 18 score 20.0 exact 1.0 guards True True follower_tokens 99
7 pressure n 10 score 17.83 exact 1.0 guards True True follower_tokens 53
8 burst n 21 score 20.0 exact 1.0 guards True True follower_tokens 145
9 pressure n 6 score 20.0 exact 1.0 guards True True follower_tokens 40
TCST_SUMMARY round+follow burst mean_score 19.55 n 5
TCST_SUMMARY round+follow pressure mean_score 19.22 n 5
```

Follower mode engaged on every trace (4-153 follower tokens), together with in-place KV append, cached decode attention, fused kernels and partial graphs: all 10 traces exact, guards pass, selftest ok. Contingency ready: if the organizers allow it, flip the TC_FOLLOW default in variants.make_variant (one line), run the CPU tests and one ship check. Scores are from a different VM than r22, so not comparable as a gain.
