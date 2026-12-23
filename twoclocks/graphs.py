"""CUDA-graph segment runner for single-request forwards of a fixed length L (bit-identical to Transformers).

A CUDA graph records a fixed list of GPU kernels once and then launches all of them with one call, which
lowers the launch cost on the CPU. The recorded kernels always read and write the same
memory, so shapes must be fixed, inputs are copied into static buffers, and outputs are overwritten by the
next replay.

L=1    : decode steps.
L=2-63 : partial final prefill chunks, one runner per exact length (engine.PARTIAL_GRAPH_LENS).
L=128  : full prefill chunks.
Partial chunks of 64-127 tokens run the lean eager path instead.

A forward is split at every attention call:

  G0      : embedding, RoPE for the positions, layer-0 norm + q/k/v projections + RoPE
  eager_i : KV append (append_kv, or torch.cat when kv_buf is off) + attention, with the Transformers
            call pattern (decode uses cached_decode_attention instead when dec_attn is on):
              L=1 or first chunk (no past)  -> no mask, enable_gqa=True, is_causal=(L>1)
              chunk with past               -> bool causal mask [1,1,L,kv], repeat_kv, is_causal=False
  G_{i+1} : layer-i o_proj + residual + norm + MLP + residual, then layer-(i+1) norm + q/k/v + RoPE
  G_last  : ... + final norm + lm_head on all L rows (only the last row if last_only) + argmax of the last
            row (lowest id among maxima)

Fixed shapes per segment, so each is captured once per process and replayed. The same kernels run on
the same values; only the launch path changes. Attention stays eager because its KV length varies.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .lean import LeanQwen2, _repeat_kv, _rotate_half, append_kv, cached_chunk_kv, cached_decode_attention

# Per process: (id(model), L, eager, fused[, True if last_only]) -> SegmentRunner; also (id(model), "lean")
# -> the shared LeanQwen2.
_CACHE: dict[tuple, "SegmentRunner"] = {}


def get_runner(model, L: int, eager: bool = False, fused: frozenset = frozenset(),
               last_only: bool = False) -> "SegmentRunner":
    """Graphs hold no request state, so one capture per (model, L, fused, last_only) is reused across fresh
    engines.
    eager=True runs the same segment code without CUDA graphs (CPU tests of the runner logic).
    fused = the fused elementwise ops (twoclocks/fused.py) captured instead of the eager ones."""
    key = (id(model), L, eager, fused) + ((True,) if last_only else ())
    if key not in _CACHE:
        lean = _CACHE[(id(model), "lean")] if (id(model), "lean") in _CACHE else LeanQwen2(model)
        _CACHE[(id(model), "lean")] = lean
        _CACHE[key] = SegmentRunner(lean, L, eager=eager, fused=fused, last_only=last_only)
    return _CACHE[key]


def get_graph_decoder(model) -> "SegmentRunner":
    """The decode (L=1) runner with the default options."""
    return get_runner(model, 1)


class SegmentRunner:
    """The n+1 graph segments of one forward of L tokens, with their static input and output buffers (n = number
    of layers). The buffers hold the last forward's values, but every forward overwrites them before reading,
    so nothing passes from one request to the next.

    run() returns self.argmax itself, not a copy: clone it if it must survive the next run (same for
    self.logits)."""

    def __init__(self, lean: LeanQwen2, L: int, eager: bool = False, fused: frozenset = frozenset(),
                 last_only: bool = False):
        self.l, self.L, self.eager, self.fused = lean, L, eager, fused
        self.last_only = last_only    # logits_to_keep=1 convention: lm_head on the last row only
        self.dec_attn = False         # cached decode attention (set per FastExecutor before each run)
        self.chunk_kv = False         # cached expanded K/V for masked chunks (set per FastExecutor)
        self.kv_buf = False           # preallocated KV append instead of torch.cat (set per FastExecutor)
        dev = lean.embed.device
        n = len(lean.layers)
        self.n = n
        self.ids = torch.zeros(1, L, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, L, dtype=torch.long, device=dev)
        self.attn_in = [torch.zeros(1, L, lean.nh * lean.hd, dtype=lean.dtype, device=dev) for _ in range(n)]
        # views used to copy SDPA output [1, nh, L, hd] -> [1, L, nh*hd] in one kernel
        self.attn_in_v = [a.view(1, L, lean.nh, lean.hd) for a in self.attn_in]
        self.q, self.k, self.v, self.h = [None] * n, [None] * n, [None] * n, [None] * n
        self.argmax = None
        self.logits = None
        self.graphs = []
        self.arange = torch.arange(L, device=dev)
        if not eager:
            self.pool = torch.cuda.graph_pool_handle()
            self._capture()

    def _pre(self, i, h):
        """First part of layer i, up to attention: norm, q/k/v projections, RoPE."""
        lw = self.l.layers[i]
        x = self.l._rms(h, lw[0], self.fused)
        shape = (1, self.L, -1, self.l.hd)
        q = F.linear(x, lw[1], lw[2]).view(shape).transpose(1, 2)
        k = F.linear(x, lw[3], lw[4]).view(shape).transpose(1, 2)
        v = F.linear(x, lw[5], lw[6]).view(shape).transpose(1, 2)
        q = self.l._apply_rope(q, self.cos, self.sin, self.fused)
        k = self.l._apply_rope(k, self.cos, self.sin, self.fused)
        return q, k, v

    def _post(self, i, h_res, o):
        """Rest of layer i after attention: o_proj, residual add, norm, MLP, residual add."""
        lw = self.l.layers[i]
        h = h_res + F.linear(o, lw[7])
        x = self.l._rms(h, lw[8], self.fused)
        return h + F.linear(self.l._act(F.linear(x, lw[9]), F.linear(x, lw[10]), self.fused), lw[11])

    def _seg(self, i):
        """The operations of segment i (see the module docstring). Outputs are stored on self, which keeps their
        memory alive: replays write into the same tensors, and later segments read them."""
        n = self.n
        if i == 0:
            h = F.embedding(self.ids, self.l.embed)
            cos, sin = self.l._rope(self.pos)
            self.cos, self.sin = cos.unsqueeze(1), sin.unsqueeze(1)
            self.h[0] = h
            self.q[0], self.k[0], self.v[0] = self._pre(0, h)
        elif i < n:
            h = self._post(i - 1, self.h[i - 1], self.attn_in[i - 1])
            self.h[i] = h
            self.q[i], self.k[i], self.v[i] = self._pre(i, h)
        else:
            h = self._post(n - 1, self.h[n - 1], self.attn_in[n - 1])
            h = self.l._rms(h, self.l.norm_w, self.fused)
            if self.last_only:                                 # Transformers: norm all rows, slice, lm_head
                h = h[:, -1:, :]
            self.logits = F.linear(h, self.l.lm_head)          # all L rows (default call) or the last row
            self.argmax = torch.argmax(self.logits[0, -1], dim=-1)

    @torch.inference_mode()
    def _capture(self):
        """Record all segments. Each one first runs twice without recording, on a side stream, so that first-use
        work is done before the capture. The segments share one memory pool."""
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                for i in range(self.n + 1):
                    self._seg(i)
        torch.cuda.current_stream().wait_stream(s)
        for i in range(self.n + 1):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                self._seg(i)
            self.graphs.append(g)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def run(self, ids, cache, need_logits: bool = True):
        """One forward of exactly L tokens for one request; updates `cache`; returns device argmax.
        need_logits=False (non-final prefill chunk): stop after the last layer's KV append, return None.
        Loop: replay segment i (gives q, k, v of layer i), then append to the KV cache and run attention
        eagerly, because their size depends on the cache length, then copy the result into the static
        input buffer of segment i+1."""
        layers = cache.layers
        past = cache.get_seq_length()
        L = self.L
        if L == 1 and not isinstance(ids, torch.Tensor):
            self.ids.fill_(int(ids[0]) if isinstance(ids, (list, tuple)) else int(ids))
        else:
            self.ids.copy_(torch.as_tensor(ids, dtype=torch.long).view(1, L), non_blocking=False)
        self.pos.copy_(self.arange + past)
        l = self.l
        if L > 1 and past > 0:
            kv = past + L
            mask = (torch.arange(kv, device=self.pos.device)[None, :] <= self.pos[0][:, None]).view(1, 1, L, kv)
        else:
            mask = None
        is_causal = L > 1 and mask is None
        first = past == 0
        for i in range(self.n):
            self._replay(i)
            lay = layers[i]
            if first and not getattr(lay, "is_initialized", False):
                k, v = cache.update(self.k[i], self.v[i], i)       # lazy init on first use
            elif self.kv_buf:
                k, v = append_kv(lay, self.k[i], self.v[i])          # in-place append (pure copies)
            else:
                lay.keys = torch.cat([lay.keys, self.k[i]], dim=-2)
                lay.values = torch.cat([lay.values, self.v[i]], dim=-2)
                k, v = lay.keys, lay.values
            if not need_logits and i == self.n - 1:
                return None
            if L == 1 and self.dec_attn:
                o = cached_decode_attention(lay, self.q[i], k, v, l.scaling, l.groups)
            elif mask is None:
                o = F.scaled_dot_product_attention(self.q[i], k, v, attn_mask=None, dropout_p=0.0,
                                                   scale=l.scaling, is_causal=is_causal, enable_gqa=True)
            else:
                ke, ve = (cached_chunk_kv(lay, k, v, L, l.groups) if self.chunk_kv
                          else (_repeat_kv(k, l.groups), _repeat_kv(v, l.groups)))
                o = F.scaled_dot_product_attention(self.q[i], ke, ve,
                                                   attn_mask=mask, dropout_p=0.0, scale=l.scaling,
                                                   is_causal=False)
            self.attn_in_v[i].copy_(o.transpose(1, 2))
        self._replay(self.n)
        return self.argmax

    def _replay(self, i):
        if self.eager:
            self._seg(i)
        else:
            self.graphs[i].replay()

    def step(self, token, cache):
        """Decode compatibility wrapper (L=1)."""
        return self.run([token] if not isinstance(token, torch.Tensor) else token, cache)
