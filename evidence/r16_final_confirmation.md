# Round 16: final engine confirmation (Kaggle T4, 2 Dec 2026, code 0febef2)

Engine: reference round order + prefix reuse + fast executor with CUDA graphs (decode, 128-chunks,
partial chunks M=2..31), cached decode attention, in-place KV append, fused RMSNorm/RoPE/SiLU*mul.
Machine: Tesla T4, Intel Xeon @ 2.00GHz x4 (Kaggle), torch 2.12.0+cu126, transformers 5.15.1.

## Practice (tools/practice.py, 3 trials; raw: evidence/kaggle_practice_r16/)

| | baseline median | optimized median | ratio | points | ablation (HF forward) |
|---|---|---|---|---|---|
| Burst p95 TTFT | 7954.5 ms | 3796.9 ms | 2.09x | 20.0 | 1.09x |
| Pressure p95 worst steady gap | 311.6 ms | 163.7 ms | 1.90x | 19.0 | 0.94x |

All 18 trials exact; all guards pass. Figures: evidence/kaggle_practice_r16/figures/.

## Live check (tools/live_check.py --baseline): all exact

- burst_mini: p95 TTFT 204.8 -> 125.4 ms (1.63x); repeated prompt served by the prefix store.
- pressure_mini: worst steady gap 259.6 -> 129.4 ms (2.01x).

## Stress: before (tonight's speed-ups off: fast/nofused/nodecattn/nokvbuf/nopartial) vs final

| seed | family | before | final |
|---|---|---|---|
| 3 | burst | 17.05 | **19.78** |
| 3 | pressure | 16.20 | **19.59** |
| 4 | burst | 16.50 | **19.56** |
| 4 | pressure | 16.04 | **19.34** |

40/40 replays exact, all guards pass, selftest ok in every process. The two jobs ran at the same
time on two Kaggle VMs (machine-to-machine noise applies, but the gap is far larger than it).
Estimated latency points on such traces: ~39/40 (from ~33/40 before tonight's changes).
