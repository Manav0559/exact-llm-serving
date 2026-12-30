# r50: which order is best for 0.25 x first-token time + 0.75 x longest pause? (simulation, 24 Dec)

Manav's question after the engine was finished. `tools/weighted_goal.py`: virtual time, both public workloads, T4 costs as
inputs. A round decodes every running reply, then reads k prompt chunks; k = 1 is the shipped order. Lower is better.
All rows, also with 6 and 4 active requests: `r50_weighted_goal.txt`.

| k (8 active requests) | Burst, ms | Pressure, ms | Burst, relative | Pressure, relative |
|---|---|---|---|---|
| 0.25 | 962 | 1300 | **0.330** | 0.318 |
| 0.5 | 652 | 1178 | 0.340 | **0.310** |
| **1 (shipped)** | **641** | 1003 | 0.339 | 0.321 |
| 2 | 656 | 837 | 0.401 | 0.392 |
| 4 | 671 | **775** | 0.497 | 0.507 |
| 6 | 708 | 776 | 0.621 | 0.628 |

"Relative" divides each time by the baseline's before adding, because the baseline's
first-token times are 27 (Burst) and 40 (Pressure) times larger than its longest pauses.

## Reading

- The answer depends on that choice. Relative to the baseline, the shipped order is within 4% of the best with 8 active
  requests. In milliseconds it is best on Burst, but k = 4 is 23% better on Pressure.
- Fewer active requests score better on the relative goal: 0.287 Burst and 0.301 Pressure with 6 active and k = 1.
- This is a different question from r20, which scored policies with the official rule on random traces.
- Limits: a simulation of two workloads. The weights are a choice, not a measured value. Not tried on a T4.

Decision: no change. The official score uses each workload's own metric, not this goal.
