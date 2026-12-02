# Scheduler re-check with the final engine's costs (simulation, 2 Dec 2026)

`tools/diag_traces.py --seeds 1 2 3 --traces 10 --fast 17.5,25.7 --base <machine>` (30 traces, virtual time).

| policy | Colab-like baseline (37/40 ms): burst | pressure | fast-CPU baseline (32/33 ms): burst | pressure |
|---|---|---|---|---|
| **round** | **19.20** | **19.19** | **17.33** | **16.50** |
| deadline:150 | 19.49 | 18.36 | 18.17 | 15.90 |
| deadline:250 | 19.69 | 11.75 | 19.50 | 10.11 |
| roundslack:0.95 | 19.26 | 19.19 | 17.35 | 16.50 |
| incumbent:1.0 | 19.38 | 18.00 | 17.46 | 15.49 |
| incumbent:0.9 | 19.26 | 18.36 | 17.43 | 15.79 |

Rule (fixed in advance): adopt only if a policy beats round on both families on both machine models.
None does; every Burst gain costs Pressure. Round order stays.
