"""Variant factory.

baseline  : the published reference engine (FIFO, reference round order, Transformers forward).
optimized : scheduler (TC_POLICY) + exact prefix reuse + fast executor (lean forward, CUDA-graph segments).
ablation  : optimized with ONE mechanism replaced. Default (TC_ABLATE=executor): Transformers forward.
            TC_ABLATE=prefix | executor | scheduler selects which (for extra analysis runs).
Experiment knobs (env): TC_POLICY = round (reference round order, default) | deadline | roundplus;
TC_GAP_MS / TC_GAP_ROUNDS (deadline), TC_EXTRA (roundplus), TC_SLICE_MS.
TC_FOLLOW=1: follower mode (a repeated prompt re-emits the earlier request's tokens); off by default.
TC_FINAL_LOGITS=all|last: the oracle's prefill-logits convention (default all = default Transformers call).
"""
from __future__ import annotations

import os
import time

from .engine import BaselinePolicy, Engine
from .policies import DeadlinePolicy, RoundPlusPolicy


def _is_qwen(model) -> bool:
    return hasattr(model, "model") and hasattr(model.model, "layers") and hasattr(model, "lm_head")


_COSTS: dict[int, tuple[float, float]] = {}
_SELFTEST: dict[tuple, tuple[str, str]] = {}


# Fallback order if the warmup self-test finds a mismatch: each tier is tried with batched decode, then
# without it (so a batching-only failure costs only batching); tiers drop the fused kernels, the chunk
# graph, the decode graph, cached attention + KV buffer and combinations, then the Transformers forward.
# Scheduler and prefix reuse stay on.
FALLBACK_TIERS = tuple(f + g + a + bt for f in ("", "/nofused")
                       for g in ("", "/nochunkgraph", "/nodecodegraph", "/nochunkgraph/nodecodegraph")
                       for a in ("", "/nodecattn/nokvbuf") for bt in ("", "/nobatch"))


# Total time the warmup self-test may spend trying tiers (T4: first tier ~32 s incl. compile, later ~10 s);
# when it is used up the Transformers path ("solo", the reference computation) is used. Start limit is 600 s.
SELFTEST_BUDGET_S = 240.0


def _free_graphs(model) -> None:
    """After an out-of-memory error, drop captured segment graphs (and their memory pools) so the next tier
    starts from free memory; graphs are re-captured on demand. The lean weights view is kept."""
    from . import graphs
    for k in [k for k in graphs._CACHE if k[0] == id(model) and k[1] != "lean"]:
        del graphs._CACHE[k]
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def checked_executor(model, device, executor: str) -> tuple[str, str]:
    """Run the bit-identity self-test once per process for fast executors, tier by tier
    (FALLBACK_TIERS); use the first tier that passes, or the Transformers path ("solo") if none does.
    Returns (executor_spec_to_use, selftest_result); the result is "ok" when the full fast path passed,
    otherwise it lists each failed tier and the tier in use."""
    if not executor.startswith("fast"):
        return executor, "n/a"
    from .model import final_logits_mode
    key = (id(model), executor, final_logits_mode())
    if key not in _SELFTEST:
        from .engine import build_executor
        from .selftest import fast_selftest
        fails, chosen = [], "solo"
        budget = float(os.environ.get("TC_SELFTEST_BUDGET_S", SELFTEST_BUDGET_S))
        t0 = time.monotonic()
        for tier in FALLBACK_TIERS:
            spec = executor + tier
            if fails and time.monotonic() - t0 > budget:   # keep warmup inside the start limit: go to "solo"
                fails.append(f"budget:{budget:.0f}s")
                break
            try:
                res = fast_selftest(model, device, lambda: build_executor(model, device, spec))
            except Exception as ex:        # an error disables this tier only
                res = f"fail:error:{type(ex).__name__}"
                if "OutOfMemory" in type(ex).__name__:
                    _free_graphs(model)
            if res == "ok":
                chosen = spec
                break
            fails.append(f"{spec}={res}")
        _SELFTEST[key] = (chosen, "ok" if not fails else "; ".join(fails + [f"using {chosen}"]))
    return _SELFTEST[key]


def calibrate(model, device, executor: str) -> tuple[float, float]:
    """Measure (decode_ms, chunk_ms) once per process with a synchronized dummy request.
    Runs inside the first make_engine call (the judge's warmup), outside any timed replay.
    Holds no prompt-derived state: the dummy prompt is a constant token."""
    key = (id(model), executor)
    if key in _COSTS:
        return _COSTS[key]
    import statistics
    import torch
    from .engine import Engine, Req
    eng = Engine(model, device, 1, BaselinePolicy(), executor=executor)
    sync = (lambda: torch.cuda.synchronize()) if str(device).startswith("cuda") else (lambda: None)
    r = Req("calib", [17] * 256, 9, 0)
    r.cache = eng.cache_factory()
    chunks, decodes = [], []
    for rep in range(2):
        r.cache = eng.cache_factory()
        tok = None
        for s in (0, 128):
            sync()
            t = time.perf_counter()
            out = eng.exec.run(r, r.prompt[s:s + 128], final=(s == 128))
            if out is not None:
                tok = out
            sync()
            chunks.append((time.perf_counter() - t) * 1e3)
        for _ in range(6):
            sync()
            t = time.perf_counter()
            tok = eng.exec.run(r, [int(tok.item())])
            int(tok.item())
            decodes.append((time.perf_counter() - t) * 1e3)
    _COSTS[key] = (statistics.median(decodes[2:]), statistics.median(chunks[1:]))
    return _COSTS[key]


def make_variant(context, variant: str):
    model, device, max_active = context.target, context.device, int(context.max_active)
    t0 = time.perf_counter()
    clock = lambda: (time.perf_counter() - t0) * 1e3  # noqa: E731
    if variant == "baseline":
        return Engine(model, device, max_active, BaselinePolicy(), prefix_cache=False, clock=clock)
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"unknown variant {variant!r}")
    ablate = os.environ.get("TC_ABLATE", "executor") if variant == "ablation" else None
    executor = os.environ.get("TC_EXECUTOR", "fast") if _is_qwen(model) and ablate != "executor" else "solo"
    # exact batched decode when >= TC_BATCH requests decode (default 3, evidence r31); TC_BATCH=0 turns it off
    batch_t = int(os.environ.get("TC_BATCH", "3")) if ablate != "batch" else 0
    if batch_t and str(device).startswith("cuda"):
        from .triton_gemv import available as _bg_available
        if not _bg_available(device):    # without Triton the batched round is per-row and slower than singles
            batch_t = 0
    if batch_t and executor.startswith("fast"):
        executor += "/batch"
    executor, selftest = checked_executor(model, device, executor) if _is_qwen(model) else (executor, "n/a")
    td, tc = calibrate(model, device, executor) if _is_qwen(model) else (12.0, 25.0)
    kind = os.environ.get("TC_POLICY", "round")
    if kind == "deadline":
        rounds = os.environ.get("TC_GAP_ROUNDS")
        policy = DeadlinePolicy(gap_ms=float(os.environ.get("TC_GAP_MS", 150)),
                                slice_ms=float(os.environ.get("TC_SLICE_MS", 40)), decode_ms=td, chunk_ms=tc,
                                gap_rounds=float(rounds) if rounds else None)
    elif kind == "roundplus":
        policy = RoundPlusPolicy(extra=int(os.environ.get("TC_EXTRA", 1)))
    else:
        policy = BaselinePolicy()
    if ablate == "scheduler":
        policy = BaselinePolicy() if kind != "round" else DeadlinePolicy(decode_ms=td, chunk_ms=tc)
    follow = os.environ.get("TC_FOLLOW", "0") == "1"      # off until the organizers confirm it is allowed
    eng = Engine(model, device, max_active, policy, prefix_cache=(ablate != "prefix"), clock=clock,
                 executor=executor, follow=follow,
                 batch_threshold=batch_t if ("/batch" in executor and "nobatch" not in executor) else 0)
    from .model import final_logits_mode
    eng.counters["fast_selftest"] = selftest
    eng.counters["executor"] = executor
    if getattr(eng.exec, "graph_error", None):          # graph capture failed: lean path actually ran
        eng.counters["executor"] = executor + " (graph capture failed: lean)"
        eng.counters["graph_error"] = eng.exec.graph_error[:200]
    eng.counters["final_logits"] = final_logits_mode()
    eng.counters["calib_decode_ms"], eng.counters["calib_chunk_ms"] = round(td, 2), round(tc, 2)
    return eng
