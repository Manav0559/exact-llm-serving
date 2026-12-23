"""CPU tests: contract and exactness logic on a tiny random Qwen2 (no GPU, no download).

Run: python tests/test_engine.py   (or pytest tests/)
"""
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twoclocks import driver  # noqa: E402
from twoclocks.model import oracle_tokens  # noqa: E402


def tiny_model(seed=0, vocab=512):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      tie_word_embeddings=True)
    m = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():   # sharpen logits so greedy paths are not degenerate
        m.lm_head.weight.mul_(8)
    return m


class FakeCanaryModel:
    """Replays adapter-canary.json logits: row i = next-token logits after the prompt + i commits."""

    def __init__(self, rows):
        from transformers import Qwen2Config
        self.rows = torch.tensor(rows, dtype=torch.float32)
        self.n = 0
        self.config = Qwen2Config(num_hidden_layers=1)

    def __call__(self, input_ids, past_key_values=None, use_cache=True, **kw):
        row = self.rows[self.n]   # the canary prompt fits one prefill chunk: forward i -> row i
        self.n += 1
        return SimpleNamespace(logits=row.expand(1, input_ids.shape[1], -1))


def ctx_for(model, device="cpu"):
    return SimpleNamespace(target=model, device=device, eos_id=0, max_active=8)


def test_canary():
    """Every variant commits the tokens expected by the official adapter canary (kit/adapter-canary.json)."""
    c = json.loads((ROOT / "kit/adapter-canary.json").read_text())
    for factory in ("baseline", "optimized", "ablation"):
        m = FakeCanaryModel(c["next_token_logits"])
        from twoclocks.variants import make_variant
        eng = make_variant(ctx_for(m), factory)
        rec = driver.run_replay(eng, [c["request"]])
        assert rec["token_ids"][c["request"]["request_id"]] == c["expected_token_ids"], (factory, rec["token_ids"])


def random_workload(rng, n, vocab, shared):
    base = [rng.randrange(vocab) for _ in range(300)]
    reqs = []
    for i in range(n):
        L = rng.choice([1, 2, 5, 37, 127, 128, 129, 200, 256, 300])
        if shared and rng.random() < 0.6:
            p = base[:L]                       # shared / repeated prefixes
            if rng.random() < 0.3 and L > 3:
                p = p[:-1] + [rng.randrange(vocab)]   # near match
        else:
            p = [rng.randrange(vocab) for _ in range(L)]
        reqs.append(dict(request_id=f"r{i}", arrival_ms=rng.choice([0, 0, 5, 20, 40]),
                         prompt_ids=p, output_tokens=rng.randint(1, 12)))
    return reqs


def check_exact(model, reqs, factory, pressure=False):
    oracle = {r["request_id"]: oracle_tokens(model, r["prompt_ids"], r["output_tokens"], device="cpu") for r in reqs}
    rec = driver.run_replay(factory(), reqs, pressure=pressure)
    bad = [k for k in oracle if rec["token_ids"][k] != oracle[k]]
    assert not bad, f"inexact: {bad}"
    return rec


def test_exact_random():
    """Random Burst workloads, with and without shared prefixes: every variant matches the oracle."""
    model = tiny_model()
    rng = random.Random(1)
    for trial in range(4):
        reqs = random_workload(rng, rng.randint(1, 14), 512, shared=trial % 2 == 0)
        for name in ("baseline", "optimized", "ablation"):
            from twoclocks.variants import make_variant
            check_exact(model, reqs, lambda: make_variant(ctx_for(model), name))


def test_pressure_trigger_and_queue():
    """Pressure traces: the other requests are released only after the trigger, 12 requests queue for 8 slots,
    and every output matches the oracle."""
    model = tiny_model(2)
    rng = random.Random(3)
    steady = [dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=[rng.randrange(512) for _ in range(40)],
                   output_tokens=12, steady=True) for i in range(4)]
    longs = [dict(request_id=f"l{i}", arrival_ms=[0, 0, 10, 10, 30, 30, 50, 50][i],
                  prompt_ids=[rng.randrange(512) for _ in range(300)], output_tokens=5) for i in range(8)]
    from twoclocks.variants import make_variant
    for name in ("baseline", "optimized"):
        rec = check_exact(model, steady + longs, lambda: make_variant(ctx_for(model), name), pressure=True)
        assert rec["trigger_ms"] is not None
        for lr in longs:
            assert rec["scheduled_arrival_ms"][lr["request_id"]] >= rec["trigger_ms"]


def envelope_trace(rng, pressure, vocab=512):
    """A trace at the official bounds: up to 24 requests, prompts 1-768, outputs 1-64, irregular
    and simultaneous arrivals, repeated prompts, shared prefixes and near matches."""
    base = [rng.randrange(vocab) for _ in range(768)]
    n = rng.randint(5 if pressure else 1, 24)
    reqs = []
    for i in range(n):
        L = rng.choice([1, 2, 3, 37, 127, 128, 129, 255, 256, 257, 500, 767, 768])
        kind = rng.random()
        if kind < 0.35:
            p = base[:L]
        elif kind < 0.5 and L > 1:
            p = base[:L - 1] + [rng.randrange(vocab)]
        elif kind < 0.6 and reqs:
            p = list(rng.choice(reqs)["prompt_ids"])
        else:
            p = [rng.randrange(vocab) for _ in range(L)]
        reqs.append(dict(request_id=f"e{i}", arrival_ms=rng.choice([0, 0, 0, 3, 7, 15, 31, 60]),
                         prompt_ids=p, output_tokens=rng.randint(1, 64)))
    if pressure:
        for i in range(4):
            reqs[i].update(steady=True, arrival_ms=0, output_tokens=rng.randint(12, 64))
        reqs[4]["arrival_ms"] = 0
    return reqs


def test_envelope_stress():
    """Traces at the official input bounds (see envelope_trace), Burst and Pressure: every variant is exact."""
    from twoclocks.variants import make_variant
    model = tiny_model(11)
    rng = random.Random(12)
    for t in range(4):
        pressure = t % 2 == 1
        reqs = envelope_trace(rng, pressure)
        for name in ("baseline", "optimized", "ablation"):
            check_exact(model, reqs, lambda: make_variant(ctx_for(model), name), pressure=pressure)


def test_fast_executor_is_used_and_prefix_hits():
    """The optimized variant runs the fast executor, and repeated prompts are served from the prefix store."""
    from twoclocks.engine import FastExecutor
    from twoclocks.variants import make_variant
    model = tiny_model(4)
    eng = make_variant(ctx_for(model), "optimized")
    assert isinstance(eng.exec, FastExecutor)
    p = [5] * 300
    reqs = [dict(request_id="a", arrival_ms=0, prompt_ids=p, output_tokens=3),
            dict(request_id="b", arrival_ms=40, prompt_ids=p, output_tokens=5),
            dict(request_id="c", arrival_ms=40, prompt_ids=p[:256], output_tokens=2)]
    oracle = {r["request_id"]: oracle_tokens(model, r["prompt_ids"], r["output_tokens"], device="cpu") for r in reqs}
    rec = driver.run_replay(eng, reqs)
    assert rec["token_ids"] == oracle, rec["token_ids"]
    # b repeats a exactly (full hit); c ends at a's NON-final boundary 256 -> partial hit (128) + recompute
    assert eng.counters["full_prompt_hits"] >= 1 and eng.counters["prefix_chunks_reused"] >= 4, eng.counters


def test_segment_runner_eager_matches_transformers():
    """The graph runner's logic (manual KV cat, masked chunk path, single copy) run eagerly on CPU must
    equal the Transformers forward bit for bit, including after a prefix-restored cache."""
    from twoclocks.engine import FastExecutor
    from twoclocks.selftest import fast_selftest
    for seed in (21, 22):
        model = tiny_model(seed)
        res = fast_selftest(model, "cpu", lambda: FastExecutor(model, "cpu", runner_mode="eager"))
        assert res == "ok", res


def test_variants_with_eager_runners_exact():
    """The graph runners' code, run eagerly on the CPU inside the engine, stays exact on official-bounds traces."""
    import os
    from twoclocks.variants import make_variant
    os.environ["TC_EXECUTOR"] = "fast-eager"
    try:
        model = tiny_model(31)
        rng = random.Random(32)
        for t in range(3):
            pressure = t == 1
            reqs = envelope_trace(rng, pressure)
            for name in ("optimized", "ablation"):
                check_exact(model, reqs, lambda: make_variant(ctx_for(model), name), pressure=pressure)
            e = make_variant(ctx_for(model), "optimized")
            assert e.counters["fast_selftest"] == "ok", e.counters
    finally:
        os.environ.pop("TC_EXECUTOR", None)


def test_nonfinal_boundary_prefix_and_aligned_lengths():
    """Prompt ending at another prompt's non-final 128-boundary must recompute its final chunk; prompts
    whose length is a multiple of 128 (final chunk is a full 128) stay exact, in every executor mode."""
    import os
    from twoclocks.variants import make_variant
    model = tiny_model(41)
    rng = random.Random(42)
    base = [rng.randrange(512) for _ in range(768)]
    reqs = [dict(request_id="long", arrival_ms=0, prompt_ids=base[:700], output_tokens=6),
            dict(request_id="b128", arrival_ms=20, prompt_ids=base[:128], output_tokens=4),
            dict(request_id="b256", arrival_ms=20, prompt_ids=base[:256], output_tokens=4),
            dict(request_id="b768", arrival_ms=20, prompt_ids=base[:768], output_tokens=3),
            dict(request_id="r256", arrival_ms=0, prompt_ids=[rng.randrange(512) for _ in range(256)], output_tokens=3)]
    for mode in ("fast", "fast-eager"):
        os.environ["TC_EXECUTOR"] = mode
        try:
            for name in ("optimized", "ablation"):
                check_exact(model, reqs, lambda: make_variant(ctx_for(model), name))
        finally:
            os.environ.pop("TC_EXECUTOR", None)


def test_final_logits_last_convention():
    """TC_FINAL_LOGITS=last (oracle uses logits_to_keep=1): every executor and the selftest follow it,
    and outputs match an oracle computed under the same convention."""
    import os
    from twoclocks.variants import make_variant
    model = tiny_model(51)
    rng = random.Random(52)
    os.environ["TC_FINAL_LOGITS"] = "last"
    try:
        for mode in ("fast", "fast-eager"):
            os.environ["TC_EXECUTOR"] = mode
            try:
                reqs = envelope_trace(rng, False)
                for name in ("optimized", "ablation"):
                    check_exact(model, reqs, lambda: make_variant(ctx_for(model), name))
                e = make_variant(ctx_for(model), "optimized")
                assert e.counters["fast_selftest"] == "ok" and e.counters["final_logits"] == "last", e.counters
            finally:
                os.environ.pop("TC_EXECUTOR", None)
    finally:
        os.environ.pop("TC_FINAL_LOGITS", None)


def test_follower_mode_exact():
    """TC_FOLLOW=1: repeated prompts re-emit the leader's tokens (<= 8 per step), detach and continue from
    the leader's KV when they need more tokens; every output matches the oracle, in every executor."""
    import os
    from twoclocks.variants import make_variant
    model = tiny_model(61)
    rng = random.Random(62)
    p1 = [rng.randrange(512) for _ in range(300)]
    p2 = [rng.randrange(512) for _ in range(128)]
    reqs = [dict(request_id="lead1", arrival_ms=0, prompt_ids=p1, output_tokens=6),
            dict(request_id="f1-more", arrival_ms=0, prompt_ids=p1, output_tokens=20),
            dict(request_id="f1-less", arrival_ms=30, prompt_ids=p1, output_tokens=3),
            dict(request_id="lead2", arrival_ms=0, prompt_ids=p2, output_tokens=12),
            dict(request_id="f2-late", arrival_ms=400, prompt_ids=p2, output_tokens=12),
            dict(request_id="f2-one", arrival_ms=5, prompt_ids=p2, output_tokens=1)]
    reqs += [dict(request_id=f"x{i}", arrival_ms=0, prompt_ids=[rng.randrange(512) for _ in range(40)],
                  output_tokens=4) for i in range(6)]
    os.environ["TC_FOLLOW"] = "1"
    try:
        for mode in ("fast", "fast-eager"):
            os.environ["TC_EXECUTOR"] = mode
            try:
                for name in ("optimized", "ablation"):
                    check_exact(model, reqs, lambda: make_variant(ctx_for(model), name))
                e = make_variant(ctx_for(model), "optimized")
                driver.run_replay(e, reqs)
                assert e.counters["follower_tokens"] > 0, e.counters
            finally:
                os.environ.pop("TC_EXECUTOR", None)
    finally:
        os.environ.pop("TC_FOLLOW", None)


def test_tiered_selftest_fallback():
    """If one CUDA-graph runner fails the warmup bit-identity self-test, only that runner is turned off:
    the engine keeps the other fast paths, the scheduler and prefix reuse, and stays exact. Broken runners
    are simulated on CPU by wrapping the eager segment runners so they return wrong logits and tokens."""
    import os
    from twoclocks import graphs, variants
    from twoclocks.variants import make_variant

    class Broken:
        def __init__(self, real):
            self.real = real

        def run(self, ids, cache, need_logits=True):
            am = self.real.run(ids, cache, need_logits=need_logits)
            if am is None:
                return None
            self.logits = self.real.logits + 1
            return (am + 1) % 512

    real_get = graphs.get_runner
    model = tiny_model(71)
    rng = random.Random(72)
    reqs = envelope_trace(rng, False)
    expect = {(128,): "fast-eager/batch/nochunkgraph", (1,): "fast-eager/batch/nodecodegraph",
              (1, 128): "fast-eager/batch/nochunkgraph/nodecodegraph"}       # batched decode on (default)
    os.environ["TC_EXECUTOR"] = "fast-eager"
    try:
        for broken, spec in expect.items():
            graphs.get_runner = lambda m, L, eager=False, fused=frozenset(), b=broken, **kw: (
                Broken(real_get(m, L, eager, fused, **kw)) if L in b else real_get(m, L, eager, fused, **kw))
            variants._SELFTEST.clear()
            check_exact(model, reqs, lambda: make_variant(ctx_for(model), "optimized"))
            e = make_variant(ctx_for(model), "optimized")
            assert e.counters["executor"] == spec, (broken, e.counters)
            assert e.counters["fast_selftest"].endswith("using " + spec), e.counters
            assert (e.exec.g1 is None) == (1 in broken) and (e.exec.g128 is None) == (128 in broken)
            assert e.store is not None and type(e.policy).__name__ == "BaselinePolicy"
    finally:
        graphs.get_runner = real_get
        variants._SELFTEST.clear()
        os.environ.pop("TC_EXECUTOR", None)
    e = make_variant(ctx_for(model), "optimized")
    assert e.counters["fast_selftest"] == "ok" and e.counters["executor"] == "fast/batch", e.counters


def test_batching_only_failure_drops_only_batching():
    """If only the batched round mismatches at warmup, the next tier is the same fast path without batching
    (graphs, fused kernels, cached attention kept), and replays stay exact."""
    from twoclocks import batched_decode, variants
    from twoclocks.variants import make_variant
    real = batched_decode.BatchedDecoder.run

    def broken(self, caches, toks):
        am, logits = real(self, caches, toks)
        return (am + 1) % 512, logits + 1
    batched_decode.BatchedDecoder.run = broken
    model = tiny_model(73)
    try:
        variants._SELFTEST.clear()
        e = make_variant(ctx_for(model), "optimized")
        assert e.counters["executor"] == "fast/batch/nobatch", e.counters
        assert e.exec.batched is None and e.counters["fast_selftest"].startswith("fast/batch=fail:batched"), e.counters
        check_exact(model, envelope_trace(random.Random(74), False), lambda: make_variant(ctx_for(model), "optimized"))
    finally:
        batched_decode.BatchedDecoder.run = real
        variants._SELFTEST.clear()


def test_cached_decode_attention_matches_math_sdpa():
    """cached_decode_attention == F.scaled_dot_product_attention forced to the math backend, bit for bit,
    for every length across rebuilds and buffer growth (fp32 and fp16 inputs, GQA 6:1)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from twoclocks.lean import DEC_ATTN_GROW, cached_decode_attention
    import torch.nn.functional as F
    from types import SimpleNamespace
    torch.manual_seed(5)
    for dtype in (torch.float32, torch.float16):
        lay = SimpleNamespace()
        k = torch.randn(1, 2, 37, 128).to(dtype)
        v = torch.randn(1, 2, 37, 128).to(dtype)
        for step in range(2 * DEC_ATTN_GROW + 5):
            k = torch.cat([k, torch.randn(1, 2, 1, 128).to(dtype)], dim=-2)
            v = torch.cat([v, torch.randn(1, 2, 1, 128).to(dtype)], dim=-2)
            q = torch.randn(1, 12, 1, 128).to(dtype)
            if step == 50:
                lay = SimpleNamespace()                    # rebuild from the cache mid-way
            with sdpa_kernel([SDPBackend.MATH]):
                ref = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, scale=128 ** -0.5,
                                                     is_causal=False, enable_gqa=True)
            got = cached_decode_attention(lay, q, k, v, 128 ** -0.5, 6)
            assert torch.equal(ref, got), (dtype, step)


def test_engine_with_cached_decode_attention_exact():
    """Force cached decode attention on (CPU tiny model, fp32): replays stay exact against the oracle,
    because the oracle's CPU SDPA is checked by the selftest; here the engine path itself is exercised."""
    import os
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from twoclocks.variants import make_variant, _SELFTEST
    model = tiny_model(81)
    rng = random.Random(82)
    os.environ["TC_EXECUTOR"] = "fast-eager/decattn/chunkkv"
    try:
        with sdpa_kernel([SDPBackend.MATH]):
            _SELFTEST.clear()
            for t in range(2):
                reqs = envelope_trace(rng, t == 1)
                check_exact(model, reqs, lambda: make_variant(ctx_for(model), "optimized"), pressure=t == 1)
            e = make_variant(ctx_for(model), "optimized")
            assert e.counters["fast_selftest"] == "ok" and e.exec.dec_attn and e.exec.chunk_kv, e.counters
    finally:
        os.environ.pop("TC_EXECUTOR", None)
        _SELFTEST.clear()


def test_cached_chunk_kv_matches_repeat_kv():
    """cached_chunk_kv returns exactly repeat_kv(k), repeat_kv(v) for each chunk, across appends, rebuilds and
    buffer growth; SDPA on the views equals SDPA on the reference tensors."""
    from twoclocks.lean import _repeat_kv, cached_chunk_kv
    import torch.nn.functional as F
    from types import SimpleNamespace
    torch.manual_seed(6)
    lay = SimpleNamespace()
    k = torch.randn(1, 2, 128, 128)
    v = torch.randn(1, 2, 128, 128)
    for step in range(7):
        L = 128 if step < 6 else 37
        k = torch.cat([k, torch.randn(1, 2, L, 128)], dim=-2)
        v = torch.cat([v, torch.randn(1, 2, L, 128)], dim=-2)
        if step == 3:
            lay = SimpleNamespace()
        ke, ve = cached_chunk_kv(lay, k, v, L, 6)
        assert torch.equal(ke, _repeat_kv(k, 6)) and torch.equal(ve, _repeat_kv(v, 6)), step
        S = k.shape[-2]
        q = torch.randn(1, 12, L, 128)
        pos = torch.arange(S - L, S)
        mask = (torch.arange(S)[None, :] <= pos[:, None]).view(1, 1, L, S)
        a = F.scaled_dot_product_attention(q, _repeat_kv(k, 6), _repeat_kv(v, 6), attn_mask=mask, scale=128 ** -0.5)
        b = F.scaled_dot_product_attention(q, ke, ve, attn_mask=mask, scale=128 ** -0.5)
        assert torch.equal(a, b), step


def test_kv_buffer_append_exact_and_prefix_safe():
    """In-place KV append (graph runners, eager mode on CPU): replays with shared prefixes, repeats, partial
    chunks and decodes stay exact; caches handed to the prefix store are never overwritten."""
    import os
    from twoclocks.variants import make_variant, _SELFTEST
    model = tiny_model(91)
    rng = random.Random(92)
    base = [rng.randrange(512) for _ in range(700)]
    reqs = [dict(request_id="a", arrival_ms=0, prompt_ids=base[:600], output_tokens=30),
            dict(request_id="b", arrival_ms=0, prompt_ids=base[:300], output_tokens=20),
            dict(request_id="c", arrival_ms=5, prompt_ids=base[:600], output_tokens=25),
            dict(request_id="d", arrival_ms=5, prompt_ids=base[:256] + [1, 2, 3], output_tokens=12),
            dict(request_id="e", arrival_ms=40, prompt_ids=base[:128], output_tokens=300)]
    os.environ["TC_EXECUTOR"] = "fast-eager/kvbuf"
    try:
        _SELFTEST.clear()
        check_exact(model, reqs, lambda: make_variant(ctx_for(model), "optimized"))
        e = make_variant(ctx_for(model), "optimized")
        assert e.counters["fast_selftest"] == "ok" and e.exec.kv_buf, e.counters
    finally:
        os.environ.pop("TC_EXECUTOR", None)
        _SELFTEST.clear()


def test_batched_gemv_replay_matches_reference_order():
    """twoclocks.batched_gemv.replay reproduces a given fp32 summation order bit for bit for every output row
    and every input row (chain, lane+tree and random trees; bias after / as first leaf)."""
    import numpy as np
    from twoclocks.batched_gemv import chain_merges, reference_dot, replay, tree_to_merges
    rng = np.random.default_rng(3)
    K, N, B = 24, 5, 3

    def rand_tree(idx):
        if len(idx) == 1:
            return int(idx[0])
        c = int(rng.integers(1, len(idx)))
        return [rand_tree(idx[:c]), rand_tree(idx[c:])]

    lanes = [[[[0, 4], [8, 12]], [[16, 20], 1]], [[[5, 9], [13, 17]], [[21, 2], [6, 10]]]]
    rest = [k for k in range(K) if k not in {0, 4, 8, 12, 16, 20, 1, 5, 9, 13, 17, 21, 2, 6, 10}]
    for k in rest:
        lanes = [lanes, k]
    orders = [chain_merges(K), tree_to_merges(rand_tree(list(rng.permutation(K))), K), tree_to_merges(lanes, K)]
    W = torch.from_numpy((rng.standard_normal((N, K)) * 3).astype(np.float16))
    X = torch.from_numpy((rng.standard_normal((B, K)) * 3).astype(np.float16))
    bias = torch.from_numpy(rng.standard_normal(N).astype(np.float16))
    for merges in orders:
        y = replay(merges, W, X)
        for b in range(B):
            for o in range(N):
                terms = (X[b].float() * W[o].float()).numpy()
                assert np.float16(reference_dot(merges, terms)) == y[b, o].numpy(), (b, o)
        yb = replay(merges, W, X, bias, "post32")
        for b in range(B):
            for o in range(N):
                terms = (X[b].float() * W[o].float()).numpy()
                ref = np.float16(np.float32(reference_dot(merges, terms) + np.float32(bias[o])))
                assert ref == yb[b, o].numpy(), (b, o)
        y16 = replay(merges, W, X, bias, "post16")
        terms = (X[0].float() * W[0].float()).numpy()
        r16 = np.float16(np.float32(np.float16(reference_dot(merges, terms))) + np.float32(bias[0]))
        assert r16 == y16[0, 0].numpy()
    m1 = chain_merges(K + 1)
    yi = replay(m1, W, X, bias, "leaf")
    terms = np.concatenate([(X[0].float() * W[0].float()).numpy(), [np.float32(bias[0])]])
    assert np.float16(reference_dot(m1, terms)) == yi[0, 0].numpy()


def test_structure_matcher_identifies_gpu_gemv_orders():
    """match_structure recognises a lanes x chain + butterfly order from its merge list (any operand order)."""
    from twoclocks.batched_gemv import match_structure, structured_merges
    K = 96
    m = structured_merges(K, lanes=8, vec=4, layout="interleave", tree="butterfly")
    swapped = [(b, a) for a, b in m]
    hits = match_structure(swapped, K)
    assert dict(lanes=8, vec=4, layout="interleave", tree="butterfly") in hits, hits
    assert not any(h["lanes"] == 16 for h in hits), hits


def test_recovered_orders_match_t4_merge_lists():
    """The generators for the two cuBLAS families reproduce the trees measured on the T4 (evidence/fprev)."""
    from twoclocks.batched_gemv import canonical, gemv2t_merges, gemvx_merges, load_merges
    for shape, gen in (("k_proj", gemvx_merges), ("q_proj", gemv2t_merges)):
        m, mode = load_merges(ROOT / f"evidence/fprev/merges_{shape}.json")
        assert mode == "post32" and canonical(gen(1536), 1536) == canonical(m, 1536), shape


def test_batched_decode_plumbing_exact():
    """Exact batched decode (per-row F.linear backend on CPU): every row equals the single-request decode, and
    replays with TC_BATCH=2 stay exact vs the oracle, with batched rounds actually used; selftest passes."""
    import os
    from twoclocks.variants import make_variant, _SELFTEST
    model = tiny_model(101)
    rng = random.Random(102)
    reqs = [dict(request_id=f"r{i}", arrival_ms=rng.choice([0, 0, 10, 30]),
                 prompt_ids=[rng.randrange(512) for _ in range(rng.choice([1, 5, 40, 128, 129, 300]))],
                 output_tokens=rng.randint(3, 20)) for i in range(10)]
    from torch.nn.attention import SDPBackend, sdpa_kernel
    for spec in ("fast-eager", "fast-eager/decattn"):
        os.environ["TC_EXECUTOR"] = spec
        os.environ["TC_BATCH"] = "2"
        try:
            with sdpa_kernel([SDPBackend.MATH]):   # cached decode attention mirrors the math backend (CPU)
                _SELFTEST.clear()
                check_exact(model, reqs, lambda: make_variant(ctx_for(model), "optimized"))
                check_exact(model, envelope_trace(rng, True), lambda: make_variant(ctx_for(model), "optimized"),
                            pressure=True)
                e = make_variant(ctx_for(model), "optimized")
                assert e.counters["fast_selftest"] == "ok" and e.exec.batched is not None, e.counters
                assert e.exec.dec_attn == ("decattn" in spec), e.counters
                driver.run_replay(e, reqs)
                assert e.counters.get("batched_rounds", 0) > 0, e.counters
        finally:
            os.environ.pop("TC_EXECUTOR", None)
            os.environ.pop("TC_BATCH", None)
            _SELFTEST.clear()


def test_batched_segment_runner_eager_matches_eager_decoder():
    """BatchedSegmentRunner (eager mode on CPU, the code that is graph-captured on CUDA) gives the same rows as
    BatchedDecoder.run_eager and as single-request decodes."""
    from twoclocks.engine import FastExecutor, Req
    from twoclocks.model import chunk_spans, new_cache
    model = tiny_model(111)
    rng = random.Random(112)
    single = FastExecutor(model, "cpu", runner_mode="eager")
    bat = FastExecutor(model, "cpu", runner_mode="eager", batched=True)
    for B in (2, 3, 5):
        prompts = [[rng.randrange(512) for _ in range(rng.choice([1, 7, 128, 200]))] for _ in range(B)]
        A, C = [], []
        for p in prompts:
            for lst, ex in ((A, single), (C, bat)):
                r = Req("x", p, 9, 0)
                r.cache = new_cache(model)
                spans = chunk_spans(len(p))
                for j, (s, e) in enumerate(spans):
                    t = ex.run(r, p[s:e], final=(j == len(spans) - 1))
                lst.append(r)
        toks = [rng.randrange(512) for _ in range(B)]
        runner = bat.batched.runner(B, eager=True)
        for step in range(4):
            rows = []
            for i, r in enumerate(A):
                single.run(r, [toks[i]])
                rows.append(single.last_logits[0, -1].clone())
            bat.lean.fused, bat.batched.kv_buf = bat.fused, bat.kv_buf
            am, logits = runner.run([r.cache for r in C], toks)
            for i in range(B):
                assert torch.equal(rows[i], logits[i]), (B, step, i)
            toks = [int(torch.argmax(x)) for x in rows]


def test_selftest_budget_falls_back_to_solo():
    """If the fast path fails and the self-test time budget is used up, the remaining tiers are skipped and the
    Transformers path ("solo") is used; replays stay exact. The first tier is always tried."""
    import os
    from twoclocks import selftest, variants
    from twoclocks.variants import make_variant
    real = selftest.fast_selftest
    calls = []

    def failing(model, device, build):
        calls.append(1)
        return "fail:injected"
    model = tiny_model(75)
    os.environ["TC_SELFTEST_BUDGET_S"] = "0"
    selftest.fast_selftest = failing
    try:
        variants._SELFTEST.clear()
        e = make_variant(ctx_for(model), "optimized")
        assert len(calls) == 1, calls
        assert e.counters["executor"] == "solo", e.counters
        assert "budget:0s" in e.counters["fast_selftest"] and e.counters["fast_selftest"].endswith("using solo"), e.counters
        check_exact(model, envelope_trace(random.Random(76), False), lambda: make_variant(ctx_for(model), "optimized"))
    finally:
        selftest.fast_selftest = real
        os.environ.pop("TC_SELFTEST_BUDGET_S", None)
        variants._SELFTEST.clear()


def test_selftest_oom_frees_graphs_and_continues():
    """An out-of-memory error in one tier drops captured graphs and the next tier is tried."""
    from twoclocks import graphs, selftest, variants
    from twoclocks.variants import make_variant
    real = selftest.fast_selftest
    n = []

    def oom_once(model, device, build):
        n.append(1)
        if len(n) == 1:
            graphs._CACHE[(id(model), 999)] = object()
            raise torch.cuda.OutOfMemoryError("injected")
        return real(model, device, build)
    model = tiny_model(77)
    selftest.fast_selftest = oom_once
    try:
        variants._SELFTEST.clear()
        e = make_variant(ctx_for(model), "optimized")
        assert (id(model), 999) not in graphs._CACHE
        assert e.counters["fast_selftest"].startswith("fast/batch=fail:error:OutOfMemoryError"), e.counters
        assert e.counters["executor"] == "fast/batch/nobatch", e.counters
        check_exact(model, envelope_trace(random.Random(78), False), lambda: make_variant(ctx_for(model), "optimized"))
    finally:
        selftest.fast_selftest = real
        variants._SELFTEST.clear()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
