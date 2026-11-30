"""Single-request decode with CUDA-graph segments (bit-identical to the Transformers forward).

A decode step is split at every attention call:

  G0      : embedding, RoPE for the position, layer-0 norm + q/k/v projections + RoPE
  eager_i : cache.update (torch.cat, as in DynamicCache) + SDPA, exactly the Transformers call
  G_{i+1} : layer-i o_proj + residual + norm + MLP + residual, then layer-(i+1) norm + q/k/v + RoPE
  G_last  : ... + final norm + lm_head + argmax (lowest id among maxima)

Each segment has fixed shapes ([1,1,hidden] for B=1 decode), so it is captured once per process and
replayed. The same kernels run with the same arguments as in eager mode; only the launch path
changes. Attention stays eager because its KV length grows every step.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .lean import LeanQwen2, _rotate_half

_CACHE: dict[int, "GraphDecoder"] = {}


def get_graph_decoder(model) -> "GraphDecoder":
    """Graphs hold no request state, so one capture per model is reused across fresh engines."""
    key = id(model)
    if key not in _CACHE:
        _CACHE[key] = GraphDecoder(LeanQwen2(model))
    return _CACHE[key]


class GraphDecoder:
    def __init__(self, lean: LeanQwen2):
        self.l = lean
        dev = lean.embed.device
        D = lean.embed.shape[1]
        self.ids = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, 1, dtype=torch.long, device=dev)
        n = len(lean.layers)
        self.attn_in = [torch.zeros(1, 1, lean.nh * lean.hd, dtype=lean.dtype, device=dev) for _ in range(n)]
        self.q, self.k, self.v, self.h = [None] * n, [None] * n, [None] * n, [None] * n
        self.argmax = None
        self.graphs = []
        self.pool = torch.cuda.graph_pool_handle()
        self.D = D
        self._capture()

    # --- segment bodies (pure functions of static buffers)
    def _pre(self, i, h, cos, sin):
        lw = self.l.layers[i]
        x = self.l._rms(h, lw[0])
        shape = (1, 1, -1, self.l.hd)
        q = F.linear(x, lw[1], lw[2]).view(shape).transpose(1, 2)
        k = F.linear(x, lw[3], lw[4]).view(shape).transpose(1, 2)
        v = F.linear(x, lw[5], lw[6]).view(shape).transpose(1, 2)
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)
        return q, k, v

    def _post(self, i, h_res, o):
        lw = self.l.layers[i]
        h = h_res + F.linear(o, lw[7])
        x = self.l._rms(h, lw[8])
        return h + F.linear(F.silu(F.linear(x, lw[9])) * F.linear(x, lw[10]), lw[11])

    def _seg(self, i):
        """Segment i: i==0 -> G0; 1..n-1 -> post(i-1)+pre(i); n -> post(n-1)+head."""
        n = len(self.l.layers)
        if i == 0:
            h = F.embedding(self.ids, self.l.embed)
            cos, sin = self.l._rope(self.pos)
            self.cos, self.sin = cos.unsqueeze(1), sin.unsqueeze(1)
            self.h[0] = h
            self.q[0], self.k[0], self.v[0] = self._pre(0, h, self.cos, self.sin)
        elif i < n:
            h = self._post(i - 1, self.h[i - 1], self.attn_in[i - 1])
            self.h[i] = h
            self.q[i], self.k[i], self.v[i] = self._pre(i, h, self.cos, self.sin)
        else:
            h = self._post(n - 1, self.h[n - 1], self.attn_in[n - 1])
            h = self.l._rms(h, self.l.norm_w)
            self.logits = F.linear(h, self.l.lm_head)
            self.argmax = torch.argmax(self.logits[0, -1], dim=-1)

    @torch.inference_mode()
    def _capture(self):
        n = len(self.l.layers)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                for i in range(n + 1):
                    self._seg(i)
        torch.cuda.current_stream().wait_stream(s)
        for i in range(n + 1):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                self._seg(i)
            self.graphs.append(g)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def step(self, token: int | torch.Tensor, cache) -> torch.Tensor:
        """One decode step for one request; returns the device argmax (int64 scalar tensor)."""
        past = cache.get_seq_length()
        if isinstance(token, torch.Tensor):
            self.ids.copy_(token.view(1, 1))
        else:
            self.ids.fill_(int(token))
        self.pos.fill_(past)
        l = self.l
        for i in range(len(l.layers)):
            self.graphs[i].replay()
            k, v = cache.update(self.k[i], self.v[i], i)
            o = F.scaled_dot_product_attention(self.q[i], k, v, attn_mask=None, dropout_p=0.0, scale=l.scaling,
                                               is_causal=False, enable_gqa=True)
            self.attn_in[i].copy_(o.transpose(1, 2).contiguous().reshape(1, 1, -1))
        self.graphs[-1].replay()
        return self.argmax
