# Exact LLM serving on one T4

An inference engine for Qwen2.5-1.5B (FP16) that serves requests arriving over time.
- It cuts time to first token and the pauses between streamed tokens.
- It keeps every output token identical to a single-request greedy reference.

Status: engine design frozen (30 Nov). Verified on a Colab T4: bit-identical output on every public
request and on 10 generated traces spanning the official input bounds.

## Layout

| Path | What |
|---|---|
| `submission.py` | Adapter: `make_engine(context, variant)` for `"optimized"` and `"ablation"` |
| `twoclocks/engine.py` | Request state, admission (max 8 active), exact chunk-aligned prefix reuse, the reference policy |
| `twoclocks/policies.py` | Alternative schedulers evaluated (deadline-feasible, round-plus); `optimized` keeps the reference round order, which scored best on stress traces |
| `twoclocks/lean.py` | Lean forward: same tensor ops as Transformers, bit-identical, less Python overhead |
| `twoclocks/graphs.py` | Decode with CUDA-graph segments; attention stays eager |
| `twoclocks/driver.py` | Practice replay driver + metrics |
| `twoclocks/sim.py`, `tools/sim_policies.py` | Virtual-time simulator for scheduling policies |
| `tools/practice.py` | Runs baseline / optimized / ablation and writes `results/practice.json` |
| `probes/` | GPU checks: bit-identity and timings |
| `tests/` | CPU tests on a tiny random model |

## Run

On a Colab T4, from the repository root, one command reproduces `results/practice.json`:

```bash
python kit/benchmark/setup_t4.py && python tools/practice.py
```

`setup_t4.py` installs the pinned stack (torch 2.12.0+cu126, transformers 5.15.1) and verifies the T4.
`practice.py` also writes `results/summary.json` and `results/traces.json`.

`tools/practice.py` runs baseline, optimized and ablation, 3 trials each, on both public workloads.
Other tools:

```bash
python tests/test_engine.py                               # CPU tests (tiny random Qwen2)
python tools/stress.py --traces 10 --seed 1               # T4: generated traces at the official bounds
python probes/lean_check.py                               # T4: bit-identity of the fast path vs Transformers
```

## Variants

- `optimized`: reference round order + fast executor + exact prefix reuse.
  - Fast executor: lean op-for-op forward; CUDA-graph segments for decode and full 128-token chunks;
    no logits for non-final chunks.
  - A warmup self-test checks bit-identity against the provided model and falls back to the
    Transformers forward if anything differs.
- State across replays: every `make_engine` call starts with an empty queue, empty KV caches and an
  empty prefix store. The per-process CUDA-graph runners keep only weights views and static
  input/output buffers. Those buffers still hold the previous forward's activations, but every
  forward overwrites them before reading, so nothing prompt-derived carries across trials.
- `ablation`: the same engine with the Transformers forward (`TC_ABLATE=executor`; `prefix` and
  `scheduler` are also available).

## Key design constraint

Changing how work is batched changes fp16 rounding and can flip a greedy token. So every forward a
request sees has the reference's shape:
- batch 1;
- 128-token prefill chunks aligned to position 0;
- then one token per decode.

Speed comes from cheaper identical forwards, the order of work, and reusing identical prefix
computations.
