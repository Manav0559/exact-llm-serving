"""Target-model helpers shared by the oracle, the engines and the probes.

Every forward here calls the provided Transformers model exactly as given (default SDPA
attention, default DynamicCache, default logits), one request per forward. This is the
computation the fast paths must reproduce bit for bit.
"""
from __future__ import annotations

import os

import torch

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
CHUNK = 128


def final_logits_mode() -> str:
    """How the oracle computes a multi-token (prefill) forward's logits.
    "all"  (default): the default Transformers call, lm_head on every row of the chunk.
    "last": logits_to_keep=1, lm_head on the last row only (what generate() does).
    The two can differ in fp16 bits on the T4, so the engine must use the same convention as the
    oracle it is compared with (evidence/r5_overlap_and_logits.md).
    Read from the environment on every call (TC_FINAL_LOGITS) so tests can switch it."""
    m = os.environ.get("TC_FINAL_LOGITS", "all")
    if m not in ("all", "last"):
        raise ValueError(f"TC_FINAL_LOGITS must be all or last, not {m!r}")
    return m


def call_kwargs(n_tokens: int) -> dict:
    """Extra kwargs for a Transformers forward of n_tokens under the current convention."""
    return {"logits_to_keep": 1} if n_tokens > 1 and final_logits_mode() == "last" else {}


def load_target(device: str = "cuda"):
    """Load the pinned model revision in FP16, evaluation mode, on `device`."""
    from transformers import Qwen2ForCausalLM

    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16)
    return model.to(device).eval()


def new_cache(model):
    """An empty KV cache for one request: per layer, keys and values of shape [1, kv_heads, length, head_dim]."""
    from transformers import DynamicCache

    return DynamicCache(config=model.config)


def argmax_lowest(logits_row: torch.Tensor) -> int:
    """Greedy token: torch.argmax returns the first (lowest-id) index among equal maxima."""
    return int(torch.argmax(logits_row, dim=-1).item())


@torch.inference_mode()
def forward(model, ids: list[int], cache, device: str = "cuda") -> torch.Tensor:
    """One forward of one request; returns the last-position logits row (fp16, on device)."""
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model(input_ids=x, past_key_values=cache, use_cache=True, **call_kwargs(len(ids)))
    return out.logits[0, -1]


def chunk_spans(n: int, chunk: int = CHUNK) -> list[tuple[int, int]]:
    """Prefill chunk boundaries [start, end), aligned to position 0 like the oracle; the last may be shorter."""
    return [(s, min(s + chunk, n)) for s in range(0, n, chunk)]


@torch.inference_mode()
def oracle_tokens(model, prompt_ids: list[int], n_out: int, device: str = "cuda",
                  chunk: int = CHUNK) -> list[int]:
    """The single-request reference: 128-token prefill chunks, then one token per decode.

    EOS is an ordinary token; exactly n_out tokens are produced.
    """
    cache = new_cache(model)
    logits = None
    for s, e in chunk_spans(len(prompt_ids), chunk):
        logits = forward(model, prompt_ids[s:e], cache, device)
    toks = [argmax_lowest(logits)]
    while len(toks) < n_out:
        logits = forward(model, [toks[-1]], cache, device)
        toks.append(argmax_lowest(logits))
    return toks
