"""Warmup self-test: the fast executor must reproduce the provided model bit for bit, or it is disabled.

Runs once per process inside the first make_engine call (warmup), on fixed synthetic
prompts (seeded token ids, never request data). Tokens are compared through their logits, and the
reference is the provided model called one request at a time, like the oracle. If any check fails, the caller
(variants.checked_executor) tries the next fallback tier. Covers:
  - a 300-token prompt: non-final full chunks (logits skipped), then a partial final chunk;
  - a 256-token prompt: a non-final chunk, then a FULL 128-token final chunk;
  - a 145-token prompt (final chunk of 17 after past) and a 20-token prompt (first chunk of 20):
    both run the per-length partial-chunk graph runners;
  - a 228-token prompt (final chunk of 100 after past) and a 90-token prompt (first chunk of 90): the
    lean path without graphs;
  - a 768-token prompt with 64 decodes (the deepest context a request can reach);
  - decodes after each prompt (70 after the first: crosses the cached-attention buffer growth),
    the final KV caches, and a cache restored from a prefix snapshot;
  - with batching on: batched decodes of B = 3 to 8 requests, row by row.
Only logits that are ever used are compared: final prefill chunks and decodes.
"""
from __future__ import annotations

import random

import torch

from .model import call_kwargs, chunk_spans, new_cache


@torch.inference_mode()
def _one(model, device, ex, prompt, tag, n_decode: int = 4):
    """Prefill `prompt`, decode n_decode tokens and compare with the provided model at each step, then compare
    the KV caches. Returns "ok" or "fail:<tag>:<where>"."""
    from .engine import Req
    ref_cache = new_cache(model)
    req = Req("selftest-" + tag, prompt, 5, 0)
    req.cache = new_cache(model)
    spans = chunk_spans(len(prompt))
    ref_logits, snapshot, tok = {}, None, None
    for j, (s, e) in enumerate(spans):
        final = j == len(spans) - 1
        x = torch.tensor([prompt[s:e]], dtype=torch.long, device=device)
        a = model(input_ids=x, past_key_values=ref_cache, use_cache=True, **call_kwargs(e - s)).logits
        ex.run(req, prompt[s:e], final=final)
        if final and not torch.equal(a, ex.last_logits):
            return f"fail:{tag}:final-chunk@{s}"
        ref_logits[s] = a
        if e == 128:
            snapshot = [(lay.keys, lay.values) for lay in req.cache.layers]
        tok = int(torch.argmax(a[0, -1]))
    for i in range(n_decode):
        x = torch.tensor([[tok]], dtype=torch.long, device=device)
        a = model(input_ids=x, past_key_values=ref_cache, use_cache=True).logits
        ex.run(req, [tok])
        if not torch.equal(a, ex.last_logits):
            return f"fail:{tag}:decode{i}"
        tok = int(torch.argmax(a[0, -1]))
    for li, (l1, l2) in enumerate(zip(ref_cache.layers, req.cache.layers)):
        if not (torch.equal(l1.keys, l2.keys) and torch.equal(l1.values, l2.values)):
            return f"fail:{tag}:kv{li}"
    if snapshot is None:                     # prompt shorter than one full chunk: no prefix case
        return "ok"
    # prefix-restored cache (as PrefixStore does), then chunk [128, 256) as a final chunk
    r2 = Req("selftest-prefix-" + tag, prompt, 1, 1)
    r2.cache = new_cache(model)
    for li, (k, v) in enumerate(snapshot):
        r2.cache.update(k, v, li)
    ex.run(r2, prompt[128:256], final=True)
    if not torch.equal(ref_logits[128], ex.last_logits):
        return f"fail:{tag}:prefix-restored"
    return "ok"


@torch.inference_mode()
def _batched_check(model, device, ex, rng) -> str:
    """Batched decode (B = 3 and 8 for 3 steps, then B = 4..7 for one step each): every row's logits must equal
    the provided model's single-request decode of that request. The requests have different prompt lengths, so
    different positions and cache sizes."""
    from .engine import Req
    vocab = min(int(model.config.vocab_size), 150_000)
    lens = [5, 40, 130, 200, 257, 17, 90, 300]
    for B in (3, 8):
        reqs, refs, toks = [], [], []
        for i in range(B):
            prompt = [rng.randrange(vocab) for _ in range(lens[i])]
            ref = new_cache(model)
            r = Req(f"selftest-batch-{B}-{i}", prompt, 4, i)
            r.cache = new_cache(model)
            spans = chunk_spans(len(prompt))
            for j, (s, e) in enumerate(spans):
                a = model(input_ids=torch.tensor([prompt[s:e]], dtype=torch.long, device=device), past_key_values=ref,
                          use_cache=True, **call_kwargs(e - s)).logits
                ex.run(r, prompt[s:e], final=(j == len(spans) - 1))
            reqs.append(r)
            refs.append(ref)
            toks.append(int(torch.argmax(a[0, -1])))
        for step in range(3):
            am = ex.run_batched(reqs, toks)
            got = ex.last_logits
            nxt = []
            for i in range(B):
                a = model(input_ids=torch.tensor([[toks[i]]], dtype=torch.long, device=device), past_key_values=refs[i],
                          use_cache=True).logits
                if not torch.equal(a[0, -1], got[i]) or int(am[i]) != int(torch.argmax(a[0, -1])):
                    return f"fail:batched:B{B}:step{step}:row{i}"
                nxt.append(int(torch.argmax(a[0, -1])))
            toks = nxt
    # every other batch size the engine can run (each has its own captured graph segments): one step each,
    # on the first B rows of the B=8 set; rows not stepped keep their caches and next tokens
    for B in (4, 5, 6, 7):
        am = ex.run_batched(reqs[:B], toks[:B])
        got = ex.last_logits
        for i in range(B):
            a = model(input_ids=torch.tensor([[toks[i]]], dtype=torch.long, device=device), past_key_values=refs[i],
                      use_cache=True).logits
            if not torch.equal(a[0, -1], got[i]) or int(am[i]) != int(torch.argmax(a[0, -1])):
                return f"fail:batched:B{B}:row{i}"
            toks[i] = int(torch.argmax(a[0, -1]))
    return "ok"


@torch.inference_mode()
def fast_selftest(model, device, make_executor) -> str:
    """Build the executor and run every check on it. Returns "ok" or the first failure as text."""
    rng = random.Random(1234)
    vocab = min(int(model.config.vocab_size), 150_000)
    ex = make_executor()
    from .lean import DEC_ATTN_GROW
    # p300: non-final full chunks, partial final chunk 44 (per-length graph), 70 decodes (cached-attention growth)
    # p256: full final chunk (128-graph); p145: partial final chunk 17 after past (per-length graph);
    # p20: a first chunk of 20 tokens (per-length graph, no past)
    # p228: final chunk of 100 after past (lean path); p90: first chunk of 90 (lean path)
    # p768: the longest prompt the contract allows, then 64 decodes: deepest context (832) and KV buffer growth
    for n, tag, nd in ((300, "p300", DEC_ATTN_GROW + 6), (256, "p256", 4), (145, "p145", 4), (20, "p20", 4),
                       (228, "p228", 4), (90, "p90", 4), (768, "p768", 64)):
        res = _one(model, device, ex, [rng.randrange(vocab) for _ in range(n)], tag, nd)
        if res != "ok":
            return res
    if getattr(ex, "batched", None) is not None:
        return _batched_check(model, device, ex, rng)
    return "ok"
