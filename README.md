# Exact LLM serving on one T4

An inference engine for Qwen2.5-1.5B (FP16) that serves requests arriving over time.
- It cuts time to first token and the pauses between streamed tokens.
- It keeps every output token identical to a single-request greedy reference.

Work in progress.

## Layout

| Path | What |
|---|---|
| `submission.py` | Adapter: `make_engine(context, variant)` for `"optimized"` and `"ablation"` |
| `twoclocks/engine.py` | Request state, admission (max 8 active), exact chunk-aligned prefix reuse, the reference policy |
| `twoclocks/policies.py` | Deadline-feasible scheduler (the optimized policy) |
| `twoclocks/lean.py` | Lean forward: same tensor ops as Transformers, bit-identical, less Python overhead |
| `twoclocks/graphs.py` | Decode with CUDA-graph segments; attention stays eager |
| `twoclocks/driver.py` | Practice replay driver + metrics |
| `twoclocks/sim.py`, `tools/sim_policies.py` | Virtual-time simulator for scheduling policies |
| `tools/practice.py` | Runs baseline / optimized / ablation and writes `results/practice.json` |
| `probes/` | GPU checks: bit-identity and timings |
| `tests/` | CPU tests on a tiny random model |

## Run

```bash
pip install -r kit/benchmark/requirements-t4.txt      # on a Colab T4: python kit/benchmark/setup_t4.py
python tools/practice.py                              # -> results/practice.json, summary.json, traces.json
python tests/test_engine.py                           # CPU tests
```

## Key design constraint

Changing how work is batched changes fp16 rounding and can flip a greedy token. So every forward a
request sees has the reference's shape:
- batch 1;
- 128-token prefill chunks aligned to position 0;
- then one token per decode.

Speed comes from cheaper identical forwards, the order of work, and reusing identical prefix
computations.
