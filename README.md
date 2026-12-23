# Exact LLM serving on one T4

An inference engine for Qwen2.5-1.5B (FP16) that serves requests arriving over time.
- It cuts time to first token and the pauses between streamed tokens.
- It keeps every output token identical to a single-request greedy reference.

Status (ship tag `final-7dec-a`): scheduler/prefix design frozen on 30 Nov; exact forward-path speed-ups added
and verified on 1-3 Dec (cached decode attention, fused elementwise kernels, per-length graphs for short final
chunks, in-place KV append, exact batched decode); warmup self-test with fallback tiers and a time budget (6-7 Dec).
Bit-identical output on every public request and on 50+ generated traces spanning the official input bounds.
Development measurements were taken on Kaggle and Colab T4s (`evidence/`, development only); official practice
numbers come from a Colab T4 run of the command below.

## Layout

| Path | What |
|---|---|
| `submission.py` | Adapter: `make_engine(context, variant)` for `"optimized"` and `"ablation"` |
| `twoclocks/engine.py` | Request state, admission (max 8 active), exact chunk-aligned prefix reuse, the reference policy |
| `twoclocks/policies.py` | Alternative schedulers evaluated (deadline-feasible, round-plus); `optimized` keeps the reference round order, which scored best on stress traces |
| `twoclocks/lean.py` | Lean forward: same tensor ops as Transformers, bit-identical, less Python overhead |
| `twoclocks/graphs.py` | Decode with CUDA-graph segments; attention stays eager |
| `twoclocks/fused.py` | Triton kernels reproducing eager fp16 elementwise results (RMSNorm, RoPE, SiLU-mul) |
| `twoclocks/batched_decode.py`, `twoclocks/batched_gemv.py`, `twoclocks/triton_gemv.py` | Exact batched decode: Triton GEMVs that replay the batch-1 cuBLAS reduction order, graph-captured per batch size |
| `twoclocks/variants.py` | Builds `optimized` / `ablation`; environment switches (table below) |
| `twoclocks/selftest.py` | Warmup self-test against the batch-1 oracle, fallback tiers, time budget |
| `twoclocks/model.py` | Reference forwards (default Transformers call, one request per forward) shared by the oracle, engines and probes |
| `twoclocks/driver.py` | Practice replay driver + metrics |
| `twoclocks/sim.py`, `tools/sim_policies.py` | Virtual-time simulator for scheduling policies |
| `tools/practice.py` | Runs baseline / optimized / ablation and writes `results/practice.json` |
| `tools/ablations.py` | Supplementary single-mechanism ablations (`TC_ABLATE=batch`, `prefix`) under `results/abl_*/` |
| `tools/live_check.py` | Fresh run of a mini-trace with oracle check and per-request timestamps |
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
python tests/test_engine.py                               # CPU tests (tiny random Qwen2), 23 tests
python tools/stress.py --traces 10 --seed 1               # T4: generated traces at the official bounds
python probes/lean_check.py                               # T4: bit-identity of the fast path vs Transformers
python probes/overlap_check.py                            # T4: decode || chunk on two streams (exactness, timing)
python probes/final_logits_check.py                       # T4: all-rows vs last-row logits convention
python tools/diag_traces.py --seeds 1 2 3 --policies round round+follow   # CPU: virtual-time diagnosis
python tools/live_check.py                                # T4: fresh optimized run on a small trace, oracle check,
                                                          #     per-request timestamps + counters (--trace FILE, --baseline)
python probes/profile_forward.py                          # T4: kernel time vs GPU idle per chunk / decode / replay
python probes/dec_attn_check.py                           # T4: cached decode attention, bitwise + timing
python probes/chunk_kv_check.py                           # T4: cached chunk K/V, bitwise + timing
python probes/fused_check.py                              # T4: fused kernels, exhaustive bitwise + timing
python probes/kvbuf_check.py                              # T4: in-place KV append, bitwise + timing
python probes/partial_verify.py                           # T4: per-length partial-chunk graphs, bitwise + oracle
python probes/first_hit.py                                # T4: no first-time cost inside a timed replay
python tools/figures.py                                   # results/ -> results/figures/ (charts, metric and counter tables; needs matplotlib)
```

## Variants

- `optimized`: reference round order + fast executor + exact prefix reuse.
  - Fast executor: lean op-for-op forward; CUDA-graph segments for decode, full 128-token chunks and
    partial final chunks of 2-63 tokens (one graph per exact length, captured at warmup); no logits
    for non-final chunks.
  - Cached decode attention: decode SDPA runs PyTorch's math backend on sm_75, which re-upcasts,
    re-expands (GQA) and re-scales the whole K/V cache every step. The engine keeps those
    elementwise results per layer and appends one row per decode; same matmul/softmax calls, so the
    output is bit-identical (`lean.py: cached_decode_attention`; `evidence/r8_dec_attn.md`,
    `evidence/r8_ab_end_to_end.md`).
  - Fused elementwise kernels (`fused.py`, Triton): RMSNorm (around the eager mean), RoPE and
    SiLU*mul, rounding at the same points as eager, IEEE division, libdevice exp/rsqrt, no FMA
    contraction (`evidence/r10_r11_fused_partial.md`, `evidence/r14_fused_ab.md`).
  - In-place KV append (`lean.py: append_kv`): each layer appends into a private buffer instead of
    `torch.cat` over the whole cache; ownership checks keep prefix snapshots safe (`evidence/r15_kvbuf.md`).
  - Exact batched decode (`batched_decode.py`, `triton_gemv.py`): when 3 or more requests are
    decoding, one forward advances all of them, reading each weight matrix once instead of once per
    request. Batching normally changes cuBLAS's summation order, so the Triton GEMV kernels replay the
    order cuBLAS uses for one row (recovered on the T4 with FPRev, Xie et al., ATC '25: per-lane
    sequential chains plus a shuffle tree for gemvx; 512-wide segments and a sequential lane sum for
    gemv2T; bias added in fp32 after the sum). RMSNorm, KV append and attention stay per request;
    everything else in the round is captured as CUDA graphs per batch size at warmup. Bit-identical to
    single decodes on the T4 (720 rows, 0 diffs); round 1.3-1.9x faster than B single decodes for
    B = 3-8; stress A/B over two seeds: Burst +0.55, Pressure +1.17, every trace exact
    (`evidence/r25`-`r31`).
  - A warmup self-test checks bit-identity against the provided model (six synthetic prompts covering
    full/partial/first chunks, graph and lean paths, 70 decodes, a prefix-restored cache; with batching
    on, also batched rounds of 3 and 8 requests row by row). On a mismatch it tries the tiers in
    `variants.FALLBACK_TIERS` order, each tier first with batched decode and then without it
    (`/nobatch`): with fused kernels on, it switches
    off the chunk graphs, the decode graph, both, and cached attention + KV buffer in turn; then the
    same eight combinations with fused kernels off; then the Transformers forward. Scheduler order and prefix reuse stay
    on in every tier. Counters `executor` and `fast_selftest` record the tier used and why.
- State across replays: every `make_engine` call starts with an empty queue, empty KV caches and an
  empty prefix store. The per-process CUDA-graph runners keep only weights views and static
  input/output buffers. Those buffers still hold the previous forward's activations, but every
  forward overwrites them before reading, so nothing prompt-derived carries across trials.
- `ablation`: the same engine with the Transformers forward (`TC_ABLATE=executor`; `prefix` and
  `scheduler` are also available). Single-mechanism comparisons on the fast path use executor
  flags, e.g. `TC_EXECUTOR=fast/nofused` or `fast/nodecattn` (see `engine.build_executor`).

## Switches (environment variables)

The judge runs the adapter with defaults and sets none of these, so the defaults are what is judged.
Changing the judged behaviour means editing the default in code (`twoclocks/model.py:
final_logits_mode`, `twoclocks/variants.py: make_variant`), running the tests, committing, and
regenerating `results/practice.json` from that commit.

| Variable | Default | Meaning |
|---|---|---|
| `TC_FINAL_LOGITS` | `all` | How the oracle computes a prefill forward's logits: `all` = default Transformers call (every row), `last` = `logits_to_keep=1`. They differ in fp16 bits on the T4; both modes are verified exact against a matching oracle. |
| `TC_FOLLOW` | `0` | `1` = follower mode: a request whose prompt equals an earlier one in the same replay re-emits that request's committed tokens (the identical computation), then continues from its KV. Off by default. |
| `TC_BATCH` | `3` | Exact batched decode when at least this many requests are decoding; `0` turns it off (also `TC_ABLATE=batch`). |
| `TC_POLICY` | `round` | Scheduler for experiments: `round`, `deadline`, `roundplus`. |
| `TC_ABLATE` | `executor` | Which mechanism the `ablation` variant replaces: `executor`, `prefix`, `scheduler`, `batch`. |
| `TC_EXECUTOR` | `fast` | Executor spec with optional flags: `/nofused`, `/fused=rms+act`, `/nodecattn`, `/nokvbuf`, `/nopartial`, `/nochunkgraph`, `/nodecodegraph`, `/chunkkv` (experiments only). |

## Evaluated and not adopted

Evidence in `evidence/` and `tools/diag_traces.py`:
- Prefill-priority schedulers (deadline, round-plus, SlackMax, RoundSlack, Incumbent): each trades Pressure
  gaps for Burst TTFT. Finishing prefill sooner puts more streams into decode at once, so every
  steady stream's round gets longer.
- Decode and prefill chunk on two CUDA streams: bit-identical, but only 3-5 ms saved per round.
- Cached expanded K/V for masked chunks: bit-identical, no measurable gain (`evidence/r9_chunk_kv.md`).
- Host-overhead work: only 4-5% of a replay is host time between forwards (`tools/host_gaps.py`).
- Batched decode with stock cuBLAS, and speculative verification: a multi-row cuBLAS forward changes fp16
  rounding, so it can flip a greedy token relative to the one-row oracle. (The adopted batched decode
  uses kernels that replay the one-row order instead; see Variants.)

## Key design constraint

Changing how work is batched changes fp16 rounding and can flip a greedy token. So every forward a
request sees has the reference's shape:
- batch 1 (a batched decode round computes each row with the one-row summation order, so each row is
  its own batch-1 forward bit for bit);
- 128-token prefill chunks aligned to position 0;
- then one token per decode.

Speed comes from cheaper identical forwards, reading the weights once for several decodes, the order of
work, and reusing identical prefix computations.
