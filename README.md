# Exact LLM serving on one T4

An inference engine for Qwen2.5-1.5B (FP16) that serves requests arriving over time on a single T4 GPU.
- It cuts the time to first token and the pauses between streamed tokens.
- It keeps every output token identical to a greedy reference that runs one request at a time.

## Results

Official practice run on a Colab T4: three trials per variant, medians, every output exact, all guards pass
(`results/summary.json`).

| Workload | Metric | Baseline | Optimized | Ablation |
|---|---|---|---|---|
| Burst | p95 time to first token | 8643 ms | **2386 ms (3.62x)** | 7943 ms (1.09x) |
| Pressure | p95 worst gap of the steady streams | 399 ms | **116 ms (3.44x)** | 437 ms (0.91x) |

The ablation is the optimized engine with the stock Transformers forward, so almost all of the gain comes from the
faster exact forwards (batched decode included). Runs that switch off only batched decode or only prefix reuse are in `results/abl_batch/` and
`results/abl_prefix/`, summarised in `results/figures/ablations.csv`.

During development the engine was exact on 200 random traces at the official input bounds (stress seeds 2-21; seeds
12-21 with batched decode on, the earlier ones before it was added). `evidence/INDEX.md` lists every development measurement and the script that made it.

The code was written with AI assistance. Details are in `report.pdf`, section 5.

## Layout

| Path | What |
|---|---|
| `submission.py` | Adapter: `make_engine(context, variant)` for `"optimized"` and `"ablation"` |
| `twoclocks/engine.py` | Request state, admission (at most 8 active), prefix reuse, executors, the reference round order |
| `twoclocks/variants.py` | Builds the variants; environment switches; self-test fallback tiers |
| `twoclocks/model.py` | Reference forwards (Transformers, one request per forward), shared by the oracle, engines and probes |
| `twoclocks/lean.py` | Lean forward: the same tensor ops as Transformers with less Python; cached decode attention; KV append |
| `twoclocks/graphs.py` | Forwards captured as CUDA graph segments; attention stays eager |
| `twoclocks/fused.py` | Triton kernels that reproduce the eager fp16 results of RMSNorm, RoPE and SiLU*mul |
| `twoclocks/batched_decode.py`, `triton_gemv.py`, `batched_gemv.py` | Exact batched decode: the round, its Triton kernels, and the summation orders on the CPU |
| `twoclocks/selftest.py` | Warmup self-test against the provided model |
| `twoclocks/policies.py`, `sim.py` | Other schedulers that were evaluated, and the virtual-time simulator |
| `twoclocks/driver.py` | Practice replay driver, metrics and scoring |
| `tools/` | Practice run, stress test, live check, simulations, figures |
| `probes/` | T4 checks: bit identity and timings of each mechanism |
| `tests/` | CPU tests on a tiny random model |
| `results/` | Official Colab T4 results |
| `evidence/` | Notes and data of the development measurements, with an index |
| `requirements.txt` | Notes that no extra packages are needed beyond the pinned T4 setup |
| `kit/` | Official files: problem statement, evaluation, public workloads, T4 setup |

## Run

On a Colab T4, from the repository root, one command reproduces `results/practice.json` (and `summary.json`,
`traces.json`):

```bash
python kit/benchmark/setup_t4.py && python tools/practice.py
```

`setup_t4.py` installs the pinned packages (torch 2.12.0+cu126, transformers 5.15.1) and checks the GPU.
`practice.py` runs baseline, optimized and ablation, three trials each, on both public workloads.

More T4 commands:

```bash
python tools/live_check.py --baseline         # small trace: oracle check, timestamps per request, counters
python tools/ablations.py                     # switch off one mechanism at a time -> results/abl_*/
python tools/stress.py --traces 10 --seed 1   # random traces at the official input bounds
python tools/replay_leak.py --cuda            # nothing survives from one replay to the next
python probes/batched_decode_check.py         # one mechanism: bit identity and timing
```

On a CPU (needs torch and transformers; figures need matplotlib):

```bash
python tests/test_engine.py                   # 23 tests
python tools/check_results.py                 # recompute the scores from the per-trial metrics in results/summary.json
python tools/stress.py --cpu-tiny --traces 4  # stress logic on a tiny model
python tools/live_check.py --tiny --out /tmp/live.json    # live check on a tiny model
python probes/fprev_gemv.py --selftest        # summation-order recovery on known trees
python tools/diag_traces.py --seeds 1 2 3 --policies round deadline:150 batched:3    # schedulers in virtual time
python tools/figures.py --out /tmp/figures     # charts and tables of results/ (default: results/figures/)
```

Every script starts with the question it answers, how to run it and where its result is written down.

## How it works

**The constraint.** Changing how work is batched changes fp16 rounding and can flip a greedy token. So every
forward computes exactly what the reference computes for that request:
- prompts in 128-token chunks aligned to position 0, one request per forward;
- then one token per decode. A batched decode round computes each row in the one-row summation order, so each row
  equals its own one-request forward bit for bit.

Speed comes from making these forwards cheaper, reading the weights once for several decodes, and reusing
identical prefix computations. The order of work is the reference round order: in the simulations no other scheduler
scored higher on both Burst and Pressure (`evidence/r20_sched_sim.md`).

**Variant `optimized`**
- *Lean forward and CUDA graphs* (`lean.py`, `graphs.py`): graphs for decode, full 128-token chunks and final chunks
  of 2-63 tokens (one graph per exact length, captured at warmup); no logits for non-final chunks.
- *Cached decode attention* (`lean.py: cached_decode_attention`): on the T4, decode attention runs PyTorch's math
  path, which converts, expands and scales the whole K/V cache at every step. The engine keeps those values per
  layer and adds one row per decode; the matmul and softmax calls are the same (`evidence/r8_dec_attn.md`).
- *Fused kernels* (`fused.py`): RMSNorm (around the eager mean), RoPE and SiLU*mul in Triton, rounding at the same
  points as the eager ops (`evidence/r10_r11_fused_partial.md`, `evidence/r14_fused_ab.md`).
- *In-place KV append* (`lean.py: append_kv`): new rows go into a private buffer instead of `torch.cat` over the whole
  cache; ownership checks keep prefix snapshots safe (`evidence/r15_kvbuf.md`).
- *Exact batched decode* (`batched_decode.py`, `triton_gemv.py`): with 3 or more requests decoding, one forward
  advances all of them and reads each weight matrix once. The Triton kernels replay the order in which cuBLAS adds up
  a single row, recovered on the T4 with the FPRev method (Xie et al., ATC '25). RMSNorm, KV append and attention stay
  per request. A round is 1.26-1.75x faster than single decodes for 3-8 requests
  (`evidence/r32_final_reverify_batch_default.md`).
- *Exact prefix reuse* (`engine.py: PrefixStore`): chunk-aligned prefixes already computed in the same replay are
  reused.

**Variant `ablation`**: the same engine with the Transformers forward. `TC_ABLATE` selects another mechanism.

**Warmup self-test** (`selftest.py`): compares the fast path with the provided model bit for bit on seven synthetic
prompts (full, partial and first chunks, graph and lean paths, the longest prompt with 64 decodes, a restored
prefix) and on batched rounds of 3 to 8 requests. On a mismatch the engine tries the tiers in
`variants.FALLBACK_TIERS`, each with and without batched decode, and in the end the Transformers forward. After 50 s
it goes straight to the Transformers forward. The counters `executor` and `fast_selftest` show the tier in use.

**State across replays**: every `make_engine` call starts with an empty queue, KV caches and prefix store. The
CUDA-graph runners are kept per process; their buffers are overwritten by every forward before they are read
(`evidence/r40_replay_leak_seed17.md`).

## Switches (environment variables)

The judge sets none of these, so the defaults are what is judged. To change the judged behaviour, edit the default in
`twoclocks/model.py: final_logits_mode` or `twoclocks/variants.py: make_variant`, run the tests, commit, and
regenerate `results/` from that commit.

| Variable | Default | Meaning |
|---|---|---|
| `TC_BATCH` | `3` | Batched decode when at least this many requests are decoding; `0` turns it off |
| `TC_ABLATE` | `executor` | What the `ablation` variant replaces: `executor`, `prefix`, `scheduler` or `batch` |
| `TC_FINAL_LOGITS` | `all` | How the oracle computes a prefill forward's logits: `all` = default Transformers call, `last` = `logits_to_keep=1`. They differ in fp16 bits; the engine is exact against the matching oracle in both modes |
| `TC_FOLLOW` | `0` | `1` = a request whose prompt equals an earlier one in the same replay re-emits that request's tokens, then continues from its KV cache |
| `TC_POLICY` | `round` | Scheduler for experiments: `round`, `deadline`, `roundplus` |
| `TC_EXECUTOR` | `fast` | Executor with optional flags for experiments: `/nofused`, `/fused=rms+act`, `/nodecattn`, `/nokvbuf`, `/nopartial`, `/nochunkgraph`, `/nodecodegraph`, `/chunkkv` |
| `TC_SELFTEST_BUDGET_S` | `50` | Time the self-test may spend on fallback tiers |

## Evaluated and not adopted

- Schedulers that favour prefill (deadline, round-plus, SlackMax, RoundSlack, Incumbent). In `evidence/r20_sched_sim.md`,
  deadline and Incumbent gain on Burst but lose on Pressure: finishing prefill sooner puts more streams into decode at
  once, so every steady stream's round gets longer. RoundSlack gains at most 0.06 points on Burst and nothing on
  Pressure. The rule was to adopt a scheduler only if it was better on both, and none was. Round-plus and SlackMax
  have no note, but `tools/sim_policies.py` and `tools/diag_traces.py` can run them.
- Decode and prefill chunk on two CUDA streams: exact, but only 3-5 ms saved per round
  (`evidence/r5_overlap_and_logits.md`).
- Cached expanded K/V for prefill chunks: exact, no measurable gain (`evidence/r9_chunk_kv.md`).
- Batched decode with stock cuBLAS, and speculative verification: a multi-row cuBLAS forward changes fp16 rounding, so
  it can flip a token.
