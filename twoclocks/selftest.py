"""Warmup self-test: the fast executor must reproduce the provided model bit for bit, or it is disabled.

Runs once per process inside the first make_engine call (the judge's warmup), on a fixed synthetic
prompt (seeded token ids, never request data). Covers: first 128-chunk (no mask), a masked 128-chunk,
a partial last chunk, decodes, a cache restored from a prefix snapshot, and the final KV caches.
"""
from __future__ import annotations

import random

import torch

from .model import chunk_spans, new_cache


@torch.inference_mode()
def fast_selftest(model, device, make_executor) -> str:
    from .engine import Req
    rng = random.Random(1234)
    vocab = int(model.config.vocab_size)
    prompt = [rng.randrange(min(vocab, 150_000)) for _ in range(300)]
    ex = make_executor()
    ref_cache = new_cache(model)
    req = Req("selftest", prompt, 5, 0)
    req.cache = new_cache(model)
    ref_logits = {}
    snapshot = None
    tok = None
    for s, e in chunk_spans(len(prompt)):
        x = torch.tensor([prompt[s:e]], dtype=torch.long, device=device)
        a = model(input_ids=x, past_key_values=ref_cache, use_cache=True).logits
        ex.run(req, prompt[s:e])
        if not torch.equal(a, ex.last_logits):
            return f"fail:chunk@{s}"
        ref_logits[s] = a
        if e == 128:
            snapshot = [(lay.keys, lay.values) for lay in req.cache.layers]
        tok = int(torch.argmax(a[0, -1]))
    for i in range(4):
        x = torch.tensor([[tok]], dtype=torch.long, device=device)
        a = model(input_ids=x, past_key_values=ref_cache, use_cache=True).logits
        ex.run(req, [tok])
        if not torch.equal(a, ex.last_logits):
            return f"fail:decode{i}"
        tok = int(torch.argmax(a[0, -1]))
    for li, (l1, l2) in enumerate(zip(ref_cache.layers, req.cache.layers)):
        if not (torch.equal(l1.keys, l2.keys) and torch.equal(l1.values, l2.values)):
            return f"fail:kv{li}"
    # prefix-restored cache (as PrefixStore does), then the next chunk through the fast path
    r2 = Req("selftest-prefix", prompt, 1, 1)
    r2.cache = new_cache(model)
    for li, (k, v) in enumerate(snapshot):
        r2.cache.update(k, v, li)
    ex.run(r2, prompt[128:256])
    if not torch.equal(ref_logits[128], ex.last_logits):
        return "fail:prefix-restored"
    return "ok"
