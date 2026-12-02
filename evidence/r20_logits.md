# Round 20: logits-convention flip rate, last-row contingency, HEAD check (Kaggle T4, 2 Dec 2026, code 8c1114c)

```
+ /usr/bin/python3 -u tools/run_many.py "python -u probes/logits_flip.py --n 300" "TC_FINAL_LOGITS=last python -u tools/stress.py --traces 10 --seed 7" "python -u probes/first_hit.py"
LF {"tag": "result", "prompts": 300, "out_tokens": 64, "sequences_differ": 0, "first_token_differs": 0, "first_diff_positions": [], "examples": []}
TCST_SUMMARY round burst mean_score 19.64 n 5
TCST_SUMMARY round pressure mean_score 18.79 n 5
=== STEP 2: python -u probes/first_hit.py
FH {"tag": "first_hit", "executor_env": "", "executor": "fast", "selftest": "ok", "exact": true, "worst_excess_ms": 5.1, "worst": {"rid": "r13", "L": 3, "final_chunk": 3, "ttft1": 22.7, "ttft2": 17.6}}
```

- 300 prompts (public-style text and random tokens, every length class 1..768) x 64 tokens: the two final-chunk logits conventions (all rows vs logits_to_keep=1) produced 0 differing sequences (0 differing first tokens). With the earlier 32 x 16 check: 0 token flips in ~19.7k tokens. The open organizer question carries ~no point risk; default stays 'all' (stock call).
- TC_FINAL_LOGITS=last stress seed 7 (last-row graph runners vs a matching oracle): all exact, guards pass, selftest ok; Burst 19.64, Pressure 18.79.
- HEAD default path: first_hit selftest ok, exact, worst first-replay excess 5.1 ms.

HEAD re-tagged as final-2dec-b.
