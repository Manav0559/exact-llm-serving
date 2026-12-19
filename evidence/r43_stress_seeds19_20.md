# r43: stress seeds 19 and 20 on the shipped engine (Colab T4, 7 Dec)

Code final-3dec-c (ae2c693), `tools/stress.py --traces 10 --seed 19` and `--seed 20`, run once each, pinned stack.
Random traces at the official bounds (1-24 requests, prompts 1-768, outputs 1-64), Burst and Pressure alternating.

| seed | traces exact (opt / base) | guards (makespan, TTFT) | mean score Burst | mean score Pressure | ratio range |
|---|---|---|---|---|---|
| 19 | 10/10 / 10/10 | all pass | 19.26 | 20.0 | 1.63-5.75 |
| 20 | 10/10 / 10/10 | all pass | 20.0 | 20.0 | 2.24-4.29 |

The one score under 20 (seed 19 trace 8, 16.31) is a 4-request Burst trace with ratio 1.63: little to overlap, not a
defect. No errors or tracebacks. Verdict: no change; the shipped engine stays exact on 20 more random traces.
