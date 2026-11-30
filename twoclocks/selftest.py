"""Warmup self-test: the fast executor must reproduce the provided model bit for bit, or it is disabled.

Runs once per process inside the first make_engine call (the judge's warmup), on fixed synthetic
prompts (seeded token ids, never request data). Covers:
  - a 300-token prompt: non-final full chunks (logits skipped), then a partial final chunk;
  - a 256-token prompt: a non-final chunk, then a FULL 128-token final chunk;
  - decodes after each prompt, the final KV caches, and a cache restored from a prefix snapshot.
Only logits that are ever used are compared: final prefill chunks and decodes.
"""
from __future__ import annotations

import random

import torch

from .model import call_kwargs, chunk_spans, new_cache


@torch.inference_mode()
def _one(model, device, ex, prompt, tag):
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
    for i in range(4):
        x = torch.tensor([[tok]], dtype=torch.long, device=device)
        a = model(input_ids=x, past_key_values=ref_cache, use_cache=True).logits
        ex.run(req, [tok])
        if not torch.equal(a, ex.last_logits):
            return f"fail:{tag}:decode{i}"
        tok = int(torch.argmax(a[0, -1]))
    for li, (l1, l2) in enumerate(zip(ref_cache.layers, req.cache.layers)):
        if not (torch.equal(l1.keys, l2.keys) and torch.equal(l1.values, l2.values)):
            return f"fail:{tag}:kv{li}"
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
def fast_selftest(model, device, make_executor) -> str:
    rng = random.Random(1234)
    vocab = min(int(model.config.vocab_size), 150_000)
    ex = make_executor()
    for n, tag in ((300, "p300"), (256, "p256")):
        res = _one(model, device, ex, [rng.randrange(vocab) for _ in range(n)], tag)
        if res != "ok":
            return res
    return "ok"
