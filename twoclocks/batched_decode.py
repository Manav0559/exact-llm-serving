"""One decode forward for B requests at once, bit-identical per row to B separate single-request decodes
(evidence r25-r31 tell how it was built and measured).

Why: a decode spends most of its time reading the weights, so one forward that reads each weight matrix once
for B requests costs much less than B forwards. The difficulty is exactness: the normal multi-row matrix product
adds the terms in another order than the one-row product of the reference, so its fp16 result can differ. The
kernels in triton_gemv.py keep the one-row order for every row.

Batched (each output element depends on its own row only, or the kernel reproduces cuBLAS's M=1 order):
  - every Linear, lm_head included: twoclocks.triton_gemv.batched_linear with the T4-measured family map (on
    CPU or when Triton is unavailable: per-row F.linear, the same call the single-request path makes);
  - embedding, RoPE (per-row positions; elementwise), residual adds, SiLU*mul (elementwise).
Per request (same operation as in the single-request path):
  - RMSNorm (its mean is a reduction whose configuration could depend on the batch shape);
  - KV append and decode attention (each request has its own cache and length).
The final logits are [B, V]; argmax per row (lowest index wins a tie, as in the single-request path).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .lean import append_kv, cached_decode_attention

LIN_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_DECODERS: dict = {}


def get_decoder(lean, use_triton: bool) -> "BatchedDecoder":
    """One decoder (and its captured graph segments) per process and model, reused by every fresh engine.
    It holds only weight views and static buffers; request state lives in each request's cache."""
    key = (id(lean), use_triton)
    if key not in _DECODERS:
        _DECODERS[key] = BatchedDecoder(lean, use_triton)
    return _DECODERS[key]


class BatchedDecoder:
    """Entry point of the batched decode: picks the captured graph segments for the current B (CUDA with
    Triton), or runs the same operations without graphs (run_eager)."""

    def __init__(self, lean, use_triton: bool):
        self.l = lean
        self.use_triton = use_triton
        if use_triton:
            import os
            from .triton_gemv import QWEN_DECODE_FAMILY, TUNED, batched_linear
            self._bl, self._fam = batched_linear, QWEN_DECODE_FAMILY
            # TC_BG_UNTUNED (experiments): use triton_gemv.CFG for all Linears instead of the tuned configs
            self._cfg = {} if os.environ.get("TC_BG_UNTUNED") else TUNED
        self.kv_buf = False                      # set by FastExecutor (same switch as the graph runners)
        self.runners: dict = {}                  # (B, fused) -> BatchedSegmentRunner (graph segments per B)
        self.graphs = use_triton                 # CUDA graphs for the batched segments (CUDA only)

    def _lin(self, x2d: torch.Tensor, W: torch.Tensor, b: torch.Tensor | None, name: str) -> torch.Tensor:
        """x2d: [B, K] -> [B, N], each row equal to F.linear on that row alone (M=1)."""
        if self.use_triton:
            fam, lanes = self._fam[name]
            bn, nw, j = self._cfg.get(name, (None, None, None))
            return self._bl(x2d.contiguous(), W, b, fam, lanes=lanes, block_n=bn, num_warps=nw, unroll=j)
        B, K = x2d.shape
        return torch.cat([F.linear(x2d[i:i + 1].view(1, 1, K), W, b).view(1, -1) for i in range(B)])

    def _rms_rows(self, h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """RMSNorm one row at a time, so its mean runs on the same shape as in a single decode."""
        return torch.cat([self.l._rms(h[i:i + 1], w) for i in range(h.shape[0])])

    def runner(self, B: int, eager: bool = False) -> "BatchedSegmentRunner":
        """The segment runner for exactly B requests, captured on first use and then kept."""
        key = (B, self.l.fused, eager)
        if key not in self.runners:
            self.runners[key] = BatchedSegmentRunner(self, B, self.l.fused, eager=eager)
        return self.runners[key]

    def prepare(self, max_b: int = 8, min_b: int = 2):
        """Capture the batched graph segments for every B up front (warmup), never inside a timed replay."""
        if self.graphs:
            for B in range(min_b, max_b + 1):
                self.runner(B)

    @torch.inference_mode()
    def run(self, caches: list, toks: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance B single-request caches by one token each. Returns (argmax [B] device tensor, logits [B, V]).
        With graphs, the logits are the runner's own buffer: the next run with the same B overwrites them."""
        if self.graphs:
            am, logits = self.runner(len(caches)).run(caches, toks)
            return am.clone(), logits
        return self.run_eager(caches, toks)

    @torch.inference_mode()
    def run_eager(self, caches: list, toks: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """The whole batched decode without graphs, in one readable loop; BatchedSegmentRunner runs the same
        operations cut into segments. Used when Triton is unavailable (e.g. on CPU)."""
        l = self.l
        B = len(caches)
        dev = l.embed.device
        H, KVH, hd = l.nh, l.nkv, l.hd
        D = H * hd
        ids = torch.tensor(toks, dtype=torch.long, device=dev).view(B, 1)
        pos = torch.tensor([c.get_seq_length() for c in caches], dtype=torch.long, device=dev).view(B, 1)
        h = F.embedding(ids, l.embed)                                   # [B, 1, D]
        cos, sin = l._rope(pos)                                         # [B, 1, hd] each, per-row positions
        cos4, sin4 = cos.view(1, 1, B, hd), sin.view(1, 1, B, hd)
        for li, (ln1, wq, bq, wk, bk, wv, bv, wo, ln2, wg, wu, wd) in enumerate(l.layers):
            res = h
            x = self._rms_rows(h, ln1).view(B, D)
            q = self._lin(x, wq, bq, "q_proj")                          # [B, H*hd]
            k = self._lin(x, wk, bk, "k_proj")                          # [B, KVH*hd]
            v = self._lin(x, wv, bv, "v_proj")
            # RoPE on [1, heads, B, hd] views: row b uses position pos[b] (cos4/sin4 row b); elementwise
            qr = l._apply_rope(q.view(B, H, hd).permute(1, 0, 2).unsqueeze(0), cos4, sin4)
            kr = l._apply_rope(k.view(B, KVH, hd).permute(1, 0, 2).unsqueeze(0), cos4, sin4)
            vv = v.view(B, 1, KVH, hd).transpose(1, 2)                  # [B, KVH, 1, hd]
            O = torch.empty((B, D), dtype=h.dtype, device=dev)
            for i, cache in enumerate(caches):
                lay = cache.layers[li]
                qb = qr[:, :, i:i + 1, :]                               # [1, H, 1, hd] (head stride hd)
                kb = kr[:, :, i:i + 1, :].contiguous()
                vb = vv[i:i + 1]
                if self.kv_buf:
                    kf, vf = append_kv(lay, kb, vb)
                else:
                    lay.keys = torch.cat([lay.keys, kb], dim=-2)
                    lay.values = torch.cat([lay.values, vb], dim=-2)
                    kf, vf = lay.keys, lay.values
                if l.dec_attn:
                    o = cached_decode_attention(lay, qb, kf, vf, l.scaling, l.groups)
                else:
                    o = F.scaled_dot_product_attention(qb, kf, vf, attn_mask=None, dropout_p=0.0, scale=l.scaling,
                                                       is_causal=False, enable_gqa=True)
                O[i].copy_(o.transpose(1, 2).reshape(D))
            h = res + self._lin(O, wo, None, "o_proj").view(B, 1, D)
            res = h
            x = self._rms_rows(h, ln2).view(B, D)
            a = l._act(self._lin(x, wg, None, "gate_proj"), self._lin(x, wu, None, "up_proj"))
            h = res + self._lin(a, wd, None, "down_proj").view(B, 1, D)
        x = self._rms_rows(h, l.norm_w).view(B, D)
        logits = self._lin(x, l.lm_head, None, "lm_head")             # [B, V]
        return torch.argmax(logits, dim=-1), logits


class BatchedSegmentRunner:
    """The batched decode forward for a fixed B, with everything except attention captured as CUDA-graph
    segments (as graphs.SegmentRunner does for single requests). Segment i: layer i-1's o_proj + residual +
    norm + MLP + residual, then layer i's norm + q/k/v + RoPE, all batched over B rows (per-row RMSNorm
    inside the graph). Between segments, per request and eager: KV append + decode attention (lengths
    differ per request, so this part stays outside the graphs). Same ops as BatchedDecoder.run_eager, so the
    same bit-identity argument holds; checked against single decodes by the warmup self-test."""

    def __init__(self, dec: BatchedDecoder, B: int, fused: frozenset, eager: bool = False):
        l = dec.l
        self.d, self.l, self.B, self.fused, self.eager = dec, l, B, fused, eager
        dev = l.embed.device
        self.n = len(l.layers)
        D = l.nh * l.hd
        self.D = D
        self.ids = torch.zeros(B, 1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(B, 1, dtype=torch.long, device=dev)
        self.attn_in = [torch.zeros(B, D, dtype=l.dtype, device=dev) for _ in range(self.n)]
        self.q, self.k, self.v, self.h = [None] * self.n, [None] * self.n, [None] * self.n, [None] * self.n
        self.logits = self.argmax = None
        self.graphs = []
        if not eager:
            self.pool = torch.cuda.graph_pool_handle()
            self._capture()

    def _rms_rows(self, h, w):
        return torch.cat([self.l._rms(h[i:i + 1], w, self.fused) for i in range(self.B)])

    def _pre(self, i, h):
        """Layer i up to attention. Returns ((q, fp32 scaled q), new key rows, new value rows)."""
        l, B = self.l, self.B
        ln1, wq, bq, wk, bk, wv, bv = l.layers[i][:7]
        x = self._rms_rows(h, ln1).view(B, self.D)
        q = self.d._lin(x, wq, bq, "q_proj")
        k = self.d._lin(x, wk, bk, "k_proj")
        v = self.d._lin(x, wv, bv, "v_proj")
        qr = l._apply_rope(q.view(B, l.nh, l.hd).permute(1, 0, 2).unsqueeze(0), self.cos4, self.sin4, self.fused)
        kr = l._apply_rope(k.view(B, l.nkv, l.hd).permute(1, 0, 2).unsqueeze(0), self.cos4, self.sin4, self.fused)
        # per-row inputs of the eager attention phase, prepared inside the graph (elementwise / copies only):
        qf = qr.float() * math.sqrt(l.scaling)          # math-SDPA's q.float() * sqrt(scale), all rows at once
        k_rows = kr[0].transpose(0, 1).contiguous()     # [B, KVH, hd]; row b = request b's new key
        v_rows = v.view(B, l.nkv, l.hd).contiguous()    # [B, KVH, hd]
        return (qr, qf), k_rows, v_rows

    def _post(self, i, h_res, O):
        """Rest of layer i after attention; O [B, D] holds the attention outputs of the B requests."""
        l, B, D = self.l, self.B, self.D
        wo, ln2, wg, wu, wd = l.layers[i][7:]
        h = h_res + self.d._lin(O, wo, None, "o_proj").view(B, 1, D)
        x = self._rms_rows(h, ln2).view(B, D)
        a = l._act(self.d._lin(x, wg, None, "gate_proj"), self.d._lin(x, wu, None, "up_proj"), self.fused)
        return h + self.d._lin(a, wd, None, "down_proj").view(B, 1, D)

    def _seg(self, i):
        """The operations of segment i; the last segment also gives the logits and the argmax."""
        l, B, n = self.l, self.B, self.n
        if i == 0:
            h = F.embedding(self.ids, l.embed)
            cos, sin = l._rope(self.pos)
            self.cos4, self.sin4 = cos.view(1, 1, B, l.hd), sin.view(1, 1, B, l.hd)
            self.h[0] = h
            self.q[0], self.k[0], self.v[0] = self._pre(0, h)
        elif i < n:
            h = self._post(i - 1, self.h[i - 1], self.attn_in[i - 1])
            self.h[i] = h
            self.q[i], self.k[i], self.v[i] = self._pre(i, h)
        else:
            h = self._post(n - 1, self.h[n - 1], self.attn_in[n - 1])
            x = self._rms_rows(h, l.norm_w).view(B, self.D)
            self.logits = self.d._lin(x, l.lm_head, None, "lm_head")
            self.argmax = torch.argmax(self.logits, dim=-1)

    @torch.inference_mode()
    def _capture(self):
        """Record all segments, in the same way as graphs.SegmentRunner._capture."""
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

    def _replay(self, i):
        if self.eager:
            self._seg(i)
        else:
            self.graphs[i].replay()

    @torch.inference_mode()
    def run(self, caches: list, toks: list[int]):
        """One batched decode. Returns the runner's own (argmax, logits) buffers; the next run overwrites them."""
        l, B, D = self.l, self.B, self.D
        self.ids.copy_(torch.tensor(toks, dtype=torch.long).view(B, 1))
        self.pos.copy_(torch.tensor([c.get_seq_length() for c in caches], dtype=torch.long).view(B, 1))
        KVH, hd = l.nkv, l.hd
        for li in range(self.n):
            self._replay(li)
            (qr, qf), k_rows, v_rows = self.q[li], self.k[li], self.v[li]
            for b, cache in enumerate(caches):
                lay = cache.layers[li]
                qb = qr[:, :, b:b + 1, :]
                kb = k_rows[b].view(1, KVH, 1, hd)               # contiguous rows: no per-request copy
                vb = v_rows[b].view(1, KVH, 1, hd)
                if self.d.kv_buf:
                    kf, vf = append_kv(lay, kb, vb)
                else:
                    lay.keys = torch.cat([lay.keys, kb], dim=-2)
                    lay.values = torch.cat([lay.values, vb], dim=-2)
                    kf, vf = lay.keys, lay.values
                if l.dec_attn:
                    o = cached_decode_attention(lay, qb, kf, vf, l.scaling, l.groups, qf=qf[:, :, b:b + 1, :])
                else:
                    o = F.scaled_dot_product_attention(qb, kf, vf, attn_mask=None, dropout_p=0.0, scale=l.scaling,
                                                       is_causal=False, enable_gqa=True)
                self.attn_in[li][b].copy_(o.transpose(1, 2).reshape(D))
        self._replay(self.n)
        return self.argmax, self.logits
