"""Inference engine: request state, admission, a pluggable scheduling policy, exact prefix reuse.

Exactness rule used throughout: every forward a request sees has the same shape and inputs as in
the judge's single-request oracle (B=1, 128-token prefill chunks aligned to position 0, then one
token per decode), so its logits are bit-identical and the greedy tokens match.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch

from .model import CHUNK, call_kwargs, chunk_spans, final_logits_mode, new_cache

Emit = Callable[[str, int], None]


@dataclass
class Req:
    rid: str
    prompt: list[int]
    n_out: int
    seq: int                      # arrival order inside the engine
    spans: list[tuple[int, int]] = field(default_factory=list)
    next_span: int = 0            # index of the next prefill span to run
    out: list[int] = field(default_factory=list)
    cache: object = None
    pending_tok: torch.Tensor | None = None   # device argmax not yet committed
    admitted_at: float = 0.0
    last_commit: float | None = None
    leader: "Req | None" = None   # follower mode: an earlier request with the identical prompt
    arrived_at: float = 0.0       # engine clock when the request was handed to step()

    @property
    def prefilling(self):
        return self.next_span < len(self.spans)

    @property
    def decoding(self):
        return self.leader is None and not self.prefilling and len(self.out) < self.n_out

    @property
    def finished(self):
        return len(self.out) >= self.n_out

    def chunks_left(self):
        return len(self.spans) - self.next_span


class PrefixStore:
    """Exact chunk-aligned prefix reuse within one replay.

    After a request runs prefill span [s, e), the KV of tokens [0, e) and the argmax of the logits at
    position e-1 are a pure function of prompt[:e] (spans are aligned to 0). Any later prompt whose
    span list contains [s, e) with the same prefix can start from that state, bit-identically.
    Tensors are shared by reference: DynamicCache appends with torch.cat, never in place.
    """

    def __init__(self, max_tokens: int = 80_000):   # ~28 KB KV per token -> <= ~2.2 GB
        self.snap: dict[tuple, tuple[list, torch.Tensor]] = {}
        self.max_tokens = max_tokens
        self.tokens = 0
        self.hits_chunks = 0

    def put(self, prefix: list[int], cache, argmax_dev: torch.Tensor):
        key = tuple(prefix)
        if key in self.snap or self.tokens + len(prefix) > self.max_tokens:
            return
        kv = [(lay.keys, lay.values) for lay in cache.layers]
        self.snap[key] = (kv, argmax_dev)
        self.tokens += len(prefix)

    def longest(self, prompt: list[int], spans: list[tuple[int, int]]):
        """Return (span_index_reached, kv, argmax) for the longest stored span end, else None."""
        for i in range(len(spans) - 1, -1, -1):
            hit = self.snap.get(tuple(prompt[:spans[i][1]]))
            if hit is not None:
                if i == len(spans) - 1 and hit[1] is None:
                    continue          # no first token stored there (non-final chunk): recompute last span
                return i + 1, hit[0], hit[1]
        return None


class SoloExecutor:
    """One request per forward, exactly the oracle's call pattern."""

    def __init__(self, model, device):
        self.model, self.device = model, device
        self.forwards = 0

    @torch.inference_mode()
    def run(self, req: Req, ids: list[int], final: bool = True) -> torch.Tensor:
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=x, past_key_values=req.cache, use_cache=True, **call_kwargs(len(ids)))
        self.forwards += 1
        return torch.argmax(out.logits[0, -1], dim=-1)   # first max = lowest id


# Partial final-chunk lengths that get their own graph runner. T4 (evidence/r10_r11_fused_partial.md,
# evidence/r13_partial_ab.md): bit-identical for every M in 2..63 (124 cases); a FIRST chunk of M <= 63 drops
# from ~31-36 ms (lean) to ~19-26 ms, which matters for short-prompt-only traces (first-hit run r17: prompts
# of 37-99 tokens took ~36 ms on the lean path vs 17 ms for 3 tokens). End-to-end stress was neutral;
# cost 1.4 GB + ~5 s warmup (peak ~4.9 GB of 15 GB). Beyond 63 the gain is small.
PARTIAL_GRAPH_LENS = tuple(range(2, 64))


class FastExecutor:
    """Same forwards as SoloExecutor, issued through the lean op-for-op mirror (twoclocks/lean.py).
    On CUDA, decode steps and full 128-token prefill chunks replay CUDA-graph segments
    (twoclocks/graphs.py); a partial last chunk runs lean eager. Bit-identity with the
    Transformers path is checked on the T4 by probes/lean_check.py."""

    def __init__(self, model, device, use_graphs: bool = True, runner_mode: str | None = None,
                 graph_decode: bool = True, graph_chunk: bool = True, dec_attn: bool | None = None,
                 chunk_kv: bool | None = None, fused: bool | None = None, partial_graphs: bool = True,
                 kv_buf: bool = True, batched: bool = False):
        """runner_mode: None = graph runners on CUDA, lean elsewhere; "eager" = segment runners without
        CUDA graphs (CPU tests of the runner logic). graph_decode / graph_chunk = False turn off one
        runner (the other paths are unchanged); used by the tiered warmup self-test fallback."""
        from .graphs import _CACHE
        from .lean import LeanQwen2
        key = (id(model), "lean")
        self.lean = _CACHE.get(key) or LeanQwen2(model)
        _CACHE[key] = self.lean
        self.device = device
        self.g1 = self.g128 = None
        self.graph_error = None
        eager = runner_mode == "eager"
        from . import fused as fk
        # fused elementwise ops: default fused.DEFAULT_OPS (set only after the T4 verification)
        ops = fk.DEFAULT_OPS if fused is None else (fk.ALL_OPS if fused is True else frozenset(fused or ()))
        self.fused = frozenset(ops) if fk.available(device) else frozenset()
        self.gM = {}                 # partial final chunks: one graph runner per exact length (captured at warmup)
        if use_graphs and (str(device).startswith("cuda") or eager):
            try:
                from .graphs import get_runner
                last = final_logits_mode() == "last"      # prefill runners follow the logits convention
                self.g1 = get_runner(model, 1, eager=eager, fused=self.fused)
                self.g128 = get_runner(model, 128, eager=eager, fused=self.fused, last_only=last)
                if graph_chunk and partial_graphs:
                    self.gM = {M: get_runner(model, M, eager=eager, fused=self.fused, last_only=last)
                               for M in PARTIAL_GRAPH_LENS}
            except Exception as ex:          # fall back to the lean eager path
                self.graph_error = repr(ex)
                self.g1 = self.g128 = None
                self.gM = {}
        from .lean import math_sdpa_available
        # cached decode attention: default on for CUDA (where decode SDPA runs the math backend)
        self.dec_attn = (str(device).startswith("cuda") if dec_attn is None else dec_attn) and math_sdpa_available()
        # cached chunk K/V: exact on the T4 but no measurable gain (evidence/r9_chunk_kv.md) -> off by default
        self.chunk_kv = False if chunk_kv is None else chunk_kv
        self.kv_buf = kv_buf          # in-place KV append for graph runners (exact on the T4, evidence/r15_kvbuf.md)
        self.batched = None            # exact batched decode (evidence r25-r29); off unless requested
        if batched:
            from . import triton_gemv
            from .batched_decode import get_decoder
            self.batched = get_decoder(self.lean, use_triton=triton_gemv.available(device))
            self.lean.fused = self.fused
            self.batched.kv_buf = self.kv_buf
            self.batched.prepare()            # capture graph segments for B = 2..8 now (warmup)
        if not graph_decode:
            self.g1 = None
        if not graph_chunk:
            self.g128 = None
            self.gM = {}
        self.forwards = 0

    @torch.inference_mode()
    def run(self, req: Req, ids: list[int], final: bool = True):
        """final=False marks a non-final prefill chunk: its logits are never used, so they are not
        computed (returns None); the KV cache is identical either way."""
        self.forwards += 1
        self.lean.dec_attn = self.dec_attn          # runners/lean are shared per process: set per call
        self.lean.chunk_kv = self.chunk_kv
        self.lean.fused = self.fused
        for g in (self.g1, self.g128, *self.gM.values()):
            if g is not None:
                g.kv_buf = self.kv_buf
        if self.g1 is not None:
            self.g1.dec_attn = self.dec_attn
        if self.g128 is not None:
            self.g128.chunk_kv = self.chunk_kv
        if not final:
            if len(ids) == 128 and self.g128 is not None:
                self.g128.run(ids, req.cache, need_logits=False)
            else:
                x = torch.tensor([ids], dtype=torch.long, device=self.device)
                self.lean.forward(x, req.cache, need_logits=False)
            self.last_logits = None
            return None
        if len(ids) == 1 and self.g1 is not None:
            am = self.g1.run(ids, req.cache).clone()
            self.last_logits = self.g1.logits
            return am
        last_only = final_logits_mode() == "last"
        if len(ids) == 128 and self.g128 is not None and self.g128.last_only == last_only:
            am = self.g128.run(ids, req.cache).clone()
            self.last_logits = self.g128.logits
            return am
        gm = self.gM.get(len(ids))
        if gm is not None and gm.last_only == last_only:
            am = gm.run(ids, req.cache).clone()
            self.last_logits = gm.logits
            return am
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        logits = self.lean.forward(x, req.cache, all_logits=not last_only)
        self.last_logits = logits
        return torch.argmax(logits[0, -1], dim=-1)


    @torch.inference_mode()
    def run_batched(self, reqs: list, toks: list[int]) -> torch.Tensor:
        """One exact batched decode for B requests (each row equals that request's single decode)."""
        self.forwards += len(reqs)
        self.lean.dec_attn = self.dec_attn
        self.lean.fused = self.fused
        self.batched.kv_buf = self.kv_buf
        am, logits = self.batched.run([r.cache for r in reqs], toks)
        self.last_logits = logits
        return am


def build_executor(model, device, spec: str):
    """spec = "solo" | "fast" | "fast-eager", optionally followed by "/nochunkgraph", "/nodecodegraph",
    "/nodecattn", "/nochunkkv" (one piece off; set by the tiered self-test in variants.checked_executor) or
    "/decattn", "/chunkkv" (force a cached-attention piece on, e.g. for CPU tests)."""
    base, *flags = spec.split("/")
    if base in ("fast", "fast-eager"):
        dec = False if "nodecattn" in flags else (True if "decattn" in flags else None)
        ckv = False if "nochunkkv" in flags else (True if "chunkkv" in flags else None)
        fz = None
        for f in flags:
            if f == "nofused":
                fz = frozenset()
            elif f == "fused":
                fz = True
            elif f.startswith("fused="):
                fz = frozenset(f[6:].split("+"))
        return FastExecutor(model, device, runner_mode="eager" if base == "fast-eager" else None,
                            graph_decode="nodecodegraph" not in flags, graph_chunk="nochunkgraph" not in flags,
                            dec_attn=dec, chunk_kv=ckv, fused=fz, partial_graphs="nopartial" not in flags,
                            kv_buf="nokvbuf" not in flags, batched="batch" in flags and "nobatch" not in flags)
    return SoloExecutor(model, device)


class Engine:
    """Holds queue + active set; each step asks the policy for actions and executes them."""

    def __init__(self, model, device, max_active: int, policy, prefix_cache: bool = False, clock=None,
                 cache_factory=None, executor: str = "solo", follow: bool = False, batch_threshold: int = 0):
        self.model, self.device, self.max_active = model, device, max_active
        self.batch_threshold = batch_threshold   # >0: decode as one batched forward when this many are decoding
        self.cache_factory = cache_factory or (lambda: new_cache(model))
        self.exec = build_executor(model, device, executor)
        self.policy = policy
        self.store = PrefixStore() if prefix_cache else None
        self.queue: list[Req] = []
        self.active: list[Req] = []
        self.n_seen = 0
        self.clock = clock or (lambda: 0.0)
        self.follow = follow
        self.leaders: dict[tuple, Req] = {}   # prompt -> first request seen with it (this replay only)
        self.counters = dict(forwards_prefill=0, forwards_decode=0, prefix_chunks_reused=0, full_prompt_hits=0,
                             follower_tokens=0)
        self.trace: list[tuple] = []          # (t, action, rid) for analysis
        self.step_commits: dict[str, int] = {}

    # ---------------------------------------------------------------- admission
    def _admit(self):
        while len(self.active) < self.max_active and self.queue:
            r = self.policy.pick_admit(self.queue, self)
            self.queue.remove(r)
            r.cache = self.cache_factory()
            r.spans = chunk_spans(len(r.prompt), CHUNK)
            r.admitted_at = self.clock()
            if self.follow:
                lead = self.leaders.get(tuple(r.prompt))
                if lead is not None:
                    r.leader = lead
                    r.next_span = len(r.spans)          # no prefill of its own
                    self.active.append(r)
                    continue
                self.leaders[tuple(r.prompt)] = r
            if self.store is not None:
                hit = self.store.longest(r.prompt, r.spans)
                if hit is not None:
                    n, kv, am = hit
                    for li, (k, v) in enumerate(kv):
                        r.cache.update(k, v, li)
                    if hasattr(r.cache, "n"):          # simulator cache: track length only
                        r.cache.n = r.spans[n - 1][1]
                    r.next_span = n
                    self.counters["prefix_chunks_reused"] += n
                    if n == len(r.spans):
                        r.pending_tok = am
                        self.counters["full_prompt_hits"] += 1
            self.active.append(r)

    # ---------------------------------------------------------------- actions
    def _ema(self, kind, dt):
        key = "ema_" + kind
        self.counters[key] = dt if key not in self.counters else 0.8 * self.counters[key] + 0.2 * dt

    def prefill_chunk(self, r: Req, emit: Emit):
        t = self.clock()
        self._prefill_chunk(r, emit)
        self._ema("chunk_ms", self.clock() - t)

    def decode(self, r: Req, emit: Emit):
        t = self.clock()
        self._decode(r, emit)
        self._ema("decode_ms", self.clock() - t)

    def can_batch(self, n: int) -> bool:
        return self.batch_threshold > 0 and n >= self.batch_threshold and getattr(self.exec, "batched", None) is not None

    def decode_batched(self, rs: list, emit: Emit):
        """All of rs advance one token in one exact batched forward; commits in the given (admission) order."""
        t = self.clock()
        am = self.exec.run_batched(rs, [r.out[-1] for r in rs])
        self.counters["forwards_decode"] += len(rs)
        self.counters["batched_rounds"] = self.counters.get("batched_rounds", 0) + 1
        self.counters["batched_rows"] = self.counters.get("batched_rows", 0) + len(rs)
        for i, r in enumerate(rs):
            r.pending_tok = am[i]
            self.commit(r, emit)
            self.trace.append((self.clock(), "D", r.rid))
        self._ema("batched_ms", self.clock() - t)

    def _prefill_chunk(self, r: Req, emit: Emit):
        s, e = r.spans[r.next_span]
        final = r.next_span == len(r.spans) - 1
        am = self.exec.run(r, r.prompt[s:e], final=final)
        r.next_span += 1
        self.counters["forwards_prefill"] += 1
        if self.store is not None:
            self.store.put(r.prompt[:e], r.cache, am)
        if not r.prefilling:
            r.pending_tok = am
            self.commit(r, emit)                 # .item() waits for the GPU
        elif str(self.device).startswith("cuda"):
            torch.cuda.synchronize()             # non-final chunk: wait too, so the scheduler's clock
                                                 # and cost estimates see the real GPU time
        self.trace.append((self.clock(), "P", r.rid))

    def _decode(self, r: Req, emit: Emit):
        am = self.exec.run(r, [r.out[-1]])
        self.counters["forwards_decode"] += 1
        r.pending_tok = am
        self.commit(r, emit)
        self.trace.append((self.clock(), "D", r.rid))

    def commit(self, r: Req, emit: Emit):
        tok = int(r.pending_tok.item())    # host-ready
        r.pending_tok = None
        r.out.append(tok)
        r.last_commit = self.clock()
        self.step_commits[r.rid] = self.step_commits.get(r.rid, 0) + 1
        emit(r.rid, tok)

    # ---------------------------------------------------------------- follower mode
    def _feed_followers(self, emit: Emit):
        """A request whose prompt equals an earlier one's gets the leader's committed tokens: the oracle
        runs the identical computation for it, so they are its exact outputs. At most 8 per step. If it
        needs more tokens than the leader makes, it continues from the leader's KV once the leader is done
        (the cache then holds prompt + n_out-1 tokens, exactly what its next decode needs)."""
        for r in self.active:
            lead = r.leader
            if lead is None:
                continue
            while len(r.out) < min(r.n_out, len(lead.out)) and self.step_commits.get(r.rid, 0) < 8:
                r.pending_tok = torch.tensor(lead.out[len(r.out)])
                self.commit(r, emit)
                self.counters["follower_tokens"] += 1
            if (len(r.out) < r.n_out and lead.finished and len(r.out) == len(lead.out)
                    and self.step_commits.get(r.rid, 0) < 8):          # a later decode this step stays <= 8
                for li, lay in enumerate(lead.cache.layers):     # detach: continue on its own
                    r.cache.update(lay.keys, lay.values, li)
                if hasattr(r.cache, "n"):
                    r.cache.n = lead.cache.n
                r.leader = None

    # ---------------------------------------------------------------- driver entry point
    def step(self, arrivals: list[dict], emit: Emit) -> None:
        self.step_commits = {}
        for a in arrivals:
            self.queue.append(Req(a["request_id"], list(a["prompt_ids"]), int(a["output_tokens"]), self.n_seen,
                                  arrived_at=self.clock()))
            self.n_seen += 1
        self._admit()
        # full-prompt prefix hits commit their first token immediately
        for r in self.active:
            if r.pending_tok is not None and not r.out:
                self.commit(r, emit)
        if self.follow:
            self._feed_followers(emit)
        self.policy.run_step(self, emit)
        if self.follow:
            self._feed_followers(emit)
        self.active = [r for r in self.active if not r.finished]
        self._admit()
        for r in self.active:
            if r.pending_tok is not None and not r.out:
                self.commit(r, emit)
        if self.follow:
            self._feed_followers(emit)


class BaselinePolicy:
    """The published target-only reference: FIFO admission; each step decodes every decoding request
    once in admission order, then runs one 128-token chunk for the oldest request still in prefill."""

    name = "baseline"

    def pick_admit(self, queue, eng):
        return queue[0]

    def run_step(self, eng: Engine, emit: Emit):
        decs = [r for r in eng.active if r.decoding and r.out]
        if eng.can_batch(len(decs)):
            eng.decode_batched(decs, emit)
        else:
            for r in decs:
                eng.decode(r, emit)
        for r in eng.active:
            if r.prefilling:
                eng.prefill_chunk(r, emit)
                break
