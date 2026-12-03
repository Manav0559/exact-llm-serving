"""One decode forward for B requests at once, bit-identical per row to B separate single-request decodes
(Stage 3 of the exact batched-decode study; evidence r25-r29).

Batched (each output element depends on its own row only, or the kernel reproduces cuBLAS's M=1 order):
  - every Linear: twoclocks.triton_gemv.batched_linear with the T4-measured family map (on CPU or when Triton
    is unavailable: per-row F.linear, the same call the single-request path makes);
  - embedding, RoPE (per-row positions; elementwise), residual adds, SiLU*mul (elementwise).
Per request (unchanged from the single-request path):
  - RMSNorm (its mean is a reduction whose configuration could depend on the batch shape);
  - KV append and decode attention (each request has its own cache and length).
The final logits are [B, V]; argmax per row (lowest index wins a tie, as in the single-request path).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import lean as _lean
from .lean import append_kv, cached_decode_attention

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False

if HAVE_TRITON:
    @triton.jit
    def _append_rows_kernel(tab_ptr, k_ptr, v_ptr, kx_ptr, vx_ptr, KVH: tl.constexpr, G: tl.constexpr,
                            HD: tl.constexpr):
        # program (b, h): request b, KV head h. tab[b] = 4 row pointers (already offset to this step's position
        # in the request's fp16 K/V buffers and fp32 expanded K*sf / V buffers) + 4 head strides (elements).
        # Pure loads/stores: the values written are the inputs' bits.
        b = tl.program_id(0)
        h = tl.program_id(1)
        base = tab_ptr + b * 8
        d = tl.arange(0, HD)
        src = (b * KVH + h) * HD + d
        kb = tl.load(base + 0).to(tl.pointer_type(tl.float16))
        vb = tl.load(base + 1).to(tl.pointer_type(tl.float16))
        kx = tl.load(base + 2).to(tl.pointer_type(tl.float32))
        vx = tl.load(base + 3).to(tl.pointer_type(tl.float32))
        hkb = tl.load(base + 4)
        hvb = tl.load(base + 5)
        hkx = tl.load(base + 6)
        hvx = tl.load(base + 7)
        tl.store(kb + h * hkb + d, tl.load(k_ptr + src))
        tl.store(vb + h * hvb + d, tl.load(v_ptr + src))
        kxv = tl.load(kx_ptr + src)
        vxv = tl.load(vx_ptr + src)
        for g in tl.static_range(G):                      # query head h*G + g reads KV head h (repeat_interleave)
            tl.store(kx + (h * G + g) * hkx + d, kxv)
            tl.store(vx + (h * G + g) * hvx + d, vxv)


def reserve_rows(lay, S0: int, groups: int, sf: float):
    """Make the request's per-layer buffers ready for one appended row at position S0, with the same ownership
    and growth rules as lean.append_kv (fp16 K/V buffer) and lean.cached_decode_attention (fp32 expanded
    K*sf / V buffers). Copies existing rows only (reallocation or rebuild). Returns (kv_state, dec_state);
    finish_rows() publishes the new length after the row is written."""
    S = S0 + 1
    st = getattr(lay, "_tc_kv", None)
    if (st is None or st[2] != S0 or st[0].shape[2] < S or lay.keys.data_ptr() != st[0].data_ptr()
            or lay.values.data_ptr() != st[1].data_ptr()):
        b, h, _, d = lay.keys.shape
        kb = torch.empty(b, h, S + _lean.KV_GROW, d, dtype=lay.keys.dtype, device=lay.keys.device)
        vb = torch.empty(b, h, S + _lean.KV_GROW, d, dtype=lay.values.dtype, device=lay.values.device)
        kb[:, :, :S0].copy_(lay.keys)
        vb[:, :, :S0].copy_(lay.values)
        st = [kb, vb, S0]
        lay._tc_kv = st
    dt = getattr(lay, "_tc_dec", None)
    if dt is None or dt[2] != S0 or dt[0].shape[2] < S:
        nkv, hd = lay.keys.shape[1], lay.keys.shape[-1]
        cap = S + _lean.DEC_ATTN_GROW
        kx = torch.empty(1, nkv * groups, cap, hd, dtype=torch.float32, device=lay.keys.device)
        vx = torch.empty(1, nkv * groups, cap, hd, dtype=torch.float32, device=lay.keys.device)
        if dt is not None and dt[2] == S0:                    # grow: copy the rows already built
            kx[:, :, :S0].copy_(dt[0][:, :, :S0])
            vx[:, :, :S0].copy_(dt[1][:, :, :S0])
        else:                                                 # (re)build from the fp16 cache (S0 rows)
            kx[:, :, :S0].copy_(lay.keys.float().repeat_interleave(groups, dim=-3) * sf)
            vx[:, :, :S0].copy_(lay.values.float().repeat_interleave(groups, dim=-3))
        dt = [kx, vx, S0]
        lay._tc_dec = dt
    return st, dt


def finish_rows(lay, st, dt, S: int):
    st[2] = S
    dt[2] = S
    lay.keys = st[0][:, :, :S]
    lay.values = st[1][:, :, :S]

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
    def __init__(self, lean, use_triton: bool):
        self.l = lean
        self.use_triton = use_triton
        if use_triton:
            import os
            from .triton_gemv import QWEN_DECODE_FAMILY, TUNED, batched_linear
            self._bl, self._fam = batched_linear, QWEN_DECODE_FAMILY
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
        return torch.cat([self.l._rms(h[i:i + 1], w) for i in range(h.shape[0])])

    def runner(self, B: int, eager: bool = False) -> "BatchedSegmentRunner":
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
        """Advance B single-request caches by one token each. Returns (argmax [B] device tensor, logits [B, V])."""
        if self.graphs:
            am, logits = self.runner(len(caches)).run(caches, toks)
            return am.clone(), logits
        return self.run_eager(caches, toks)

    @torch.inference_mode()
    def run_eager(self, caches: list, toks: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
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
    norm + MLP + residual, then layer i's norms + q/k/v + RoPE, all batched over B rows (per-row RMSNorm
    inside the graph). Between segments, per request and eager: KV append + decode attention (lengths
    differ per request, so this part stays outside the graphs). Same ops as BatchedDecoder.run, so the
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
        # Row appends inside the graph (fast path: cached decode attention + KV buffers): a per-layer table of
        # destination row pointers, refreshed once per round; idle rounds point it at scratch buffers.
        self.kernel = dec.use_triton and HAVE_TRITON and str(dev).startswith("cuda")
        self.tab = torch.zeros(self.n, B, 8, dtype=torch.long, device=dev)
        self.scr16 = torch.zeros(l.nkv * l.hd, dtype=l.dtype, device=dev)
        self.scr32 = torch.zeros(l.nh * l.hd, dtype=torch.float32, device=dev)
        hd = l.hd
        self.scratch_row = [self.scr16.data_ptr(), self.scr16.data_ptr(), self.scr32.data_ptr(),
                            self.scr32.data_ptr(), hd, hd, hd, hd]
        self.tab.copy_(torch.tensor(self.scratch_row * (self.n * B), dtype=torch.long).view(self.n, B, 8))
        self.cpu_rows = None                     # CPU reference: [(layer, row, kv_state, dec_state, S0)]
        # AV output written by matmul(out=) into an fp32 staging buffer; the fp16 cast happens in the graph
        import os
        self.stage = os.environ.get("TC_BD_STAGE", "0") == "1"
        self.stage_buf = [torch.zeros(B, l.nh, 1, hd, dtype=torch.float32, device=dev) for _ in range(self.n)]
        if not eager:
            self.pool = torch.cuda.graph_pool_handle()
            self._capture()
            self.qf_rows = [[self.q[i][1][:, :, b:b + 1, :] for b in range(B)] for i in range(self.n)]
            self.out_rows = [[self.attn_in[i][b] for b in range(B)] for i in range(self.n)]
            self.stage_rows = [[self.stage_buf[i][b:b + 1] for b in range(B)] for i in range(self.n)]

    def _rms_rows(self, h, w):
        return torch.cat([self.l._rms(h[i:i + 1], w, self.fused) for i in range(self.B)])

    def _pre(self, i, h):
        l, B = self.l, self.B
        ln1, wq, bq, wk, bk, wv, bv = l.layers[i][:7]
        x = self._rms_rows(h, ln1).view(B, self.D)
        q = self.d._lin(x, wq, bq, "q_proj")
        k = self.d._lin(x, wk, bk, "k_proj")
        v = self.d._lin(x, wv, bv, "v_proj")
        qr = l._apply_rope(q.view(B, l.nh, l.hd).permute(1, 0, 2).unsqueeze(0), self.cos4, self.sin4, self.fused)
        kr = l._apply_rope(k.view(B, l.nkv, l.hd).permute(1, 0, 2).unsqueeze(0), self.cos4, self.sin4, self.fused)
        # per-row inputs of the eager attention phase, prepared inside the graph (elementwise / copies only):
        sf = math.sqrt(l.scaling)
        qf = qr.float() * sf                            # math-SDPA's q.float() * sqrt(scale), all rows at once
        k_rows = kr[0].transpose(0, 1).contiguous()     # [B, KVH, hd]; row b = request b's new key
        v_rows = v.view(B, l.nkv, l.hd).contiguous()    # [B, KVH, hd]
        kx_rows = k_rows.float() * sf                   # cached_decode_attention's new row: fp32(k) * sf
        vx_rows = v_rows.float()
        self._append(i, k_rows, v_rows, kx_rows, vx_rows)
        return (qr, qf), k_rows, v_rows

    def _append(self, i, k_rows, v_rows, kx_rows, vx_rows):
        l = self.l
        if self.kernel:
            _append_rows_kernel[(self.B, l.nkv)](self.tab[i], k_rows, v_rows, kx_rows, vx_rows, KVH=l.nkv,
                                                 G=l.groups, HD=l.hd)
        elif self.cpu_rows is not None:                  # CPU reference of the kernel (same index math)
            G, hd = l.groups, l.hd
            for li, b, st, dt, S0 in self.cpu_rows:
                if li != i:
                    continue
                st[0][0, :, S0].copy_(k_rows[b])
                st[1][0, :, S0].copy_(v_rows[b])
                dt[0][0, :, S0].view(l.nkv, G, hd).copy_(kx_rows[b].view(l.nkv, 1, hd).expand(l.nkv, G, hd))
                dt[1][0, :, S0].view(l.nkv, G, hd).copy_(vx_rows[b].view(l.nkv, 1, hd).expand(l.nkv, G, hd))

    def _post(self, i, h_res, O):
        l, B, D = self.l, self.B, self.D
        wo, ln2, wg, wu, wd = l.layers[i][7:]
        h = h_res + self.d._lin(O, wo, None, "o_proj").view(B, 1, D)
        x = self._rms_rows(h, ln2).view(B, D)
        a = l._act(self.d._lin(x, wg, None, "gate_proj"), self.d._lin(x, wu, None, "up_proj"), self.fused)
        return h + self.d._lin(a, wd, None, "down_proj").view(B, 1, D)

    def _seg(self, i):
        l, B, n = self.l, self.B, self.n
        if i == 0:
            h = F.embedding(self.ids, l.embed)
            cos, sin = l._rope(self.pos)
            self.cos4, self.sin4 = cos.view(1, 1, B, l.hd), sin.view(1, 1, B, l.hd)
            self.h[0] = h
            self.q[0], self.k[0], self.v[0] = self._pre(0, h)
        elif i < n:
            h = self._post(i - 1, self.h[i - 1], self._attn_out(i - 1))
            self.h[i] = h
            self.q[i], self.k[i], self.v[i] = self._pre(i, h)
        else:
            h = self._post(n - 1, self.h[n - 1], self._attn_out(n - 1))
            x = self._rms_rows(h, l.norm_w).view(B, self.D)
            self.logits = self.d._lin(x, l.lm_head, None, "lm_head")
            self.argmax = torch.argmax(self.logits, dim=-1)

    def _attn_out(self, i):
        if self.stage:                                   # fp32 AV output -> fp16 (the .to(q.dtype) of the eager path)
            return self.stage_buf[i].to(self.l.dtype).view(self.B, self.D)
        return self.attn_in[i]

    @torch.inference_mode()
    def _capture(self):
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
        l, B, D = self.l, self.B, self.D
        self.ids.copy_(torch.tensor(toks, dtype=torch.long).view(B, 1))
        S0s = [c.get_seq_length() for c in caches]
        self.pos.copy_(torch.tensor(S0s, dtype=torch.long).view(B, 1))
        if l.dec_attn and self.d.kv_buf:
            return self._run_fast(caches, S0s)
        self.cpu_rows = None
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
                if self.stage:
                    self.stage_buf[li][b].copy_(o.transpose(1, 2).reshape(l.nh, 1, hd))
                else:
                    self.attn_in[li][b].copy_(o.transpose(1, 2).reshape(D))
        self._replay(self.n)
        return self.argmax, self.logits

    def _run_fast(self, caches: list, S0s: list[int]):
        """Cached decode attention + KV buffers: buffers are reserved once per round (Python, no kernels unless a
        buffer grows), the new rows are written by the graph segments (one kernel per layer), and the eager phase
        per request is only attention's two matmuls and softmax, as in cached_decode_attention."""
        l, B, n, hd = self.l, self.B, self.n, self.l.hd
        sf = math.sqrt(l.scaling)
        groups, dtype = l.groups, l.dtype
        res = []
        tab = []
        for li in range(n):
            row = []
            for b, cache in enumerate(caches):
                S0 = S0s[b]
                st, dt = reserve_rows(cache.layers[li], S0, groups, sf)
                row.append((st, dt))
                kb, vb, kx, vx = st[0], st[1], dt[0], dt[1]
                tab += [kb.data_ptr() + S0 * hd * kb.element_size(), vb.data_ptr() + S0 * hd * vb.element_size(),
                        kx.data_ptr() + S0 * hd * 4, vx.data_ptr() + S0 * hd * 4,
                        kb.shape[2] * hd, vb.shape[2] * hd, kx.shape[2] * hd, vx.shape[2] * hd]
            res.append(row)
        if self.kernel:
            self.tab.copy_(torch.tensor(tab, dtype=torch.long).view(n, B, 8))
            self.cpu_rows = None
        else:
            self.cpu_rows = [(li, b, res[li][b][0], res[li][b][1], S0s[b]) for li in range(n) for b in range(B)]
        eager = self.eager
        for li in range(n):
            self._replay(li)
            if eager:
                qf = self.q[li][1]
                qfr = [qf[:, :, b:b + 1, :] for b in range(B)]
            else:
                qfr = self.qf_rows[li]
            for b in range(B):
                S = S0s[b] + 1
                kx, vx = res[li][b][1][0], res[li][b][1][1]
                attn = torch.matmul(qfr[b], kx[:, :, :S].transpose(-2, -1))
                attn = torch._safe_softmax(attn, -1)
                if self.stage:
                    torch.matmul(attn, vx[:, :, :S], out=self.stage_buf[li][b:b + 1] if eager else self.stage_rows[li][b])
                else:
                    o = torch.matmul(attn, vx[:, :, :S]).to(dtype)
                    (self.attn_in[li][b] if eager else self.out_rows[li][b]).copy_(o.transpose(1, 2).reshape(self.D))
        self._replay(n)
        for li in range(n):
            for b, cache in enumerate(caches):
                st, dt = res[li][b]
                finish_rows(cache.layers[li], st, dt, S0s[b] + 1)
        self.cpu_rows = None
        if self.kernel:                                   # idle rounds must not write into request buffers
            self.tab.copy_(self._scratch_tab())
        return self.argmax, self.logits

    def _scratch_tab(self):
        if not hasattr(self, "_scr_tab"):
            self._scr_tab = torch.tensor(self.scratch_row * (self.n * self.B), dtype=torch.long,
                                         device=self.tab.device).view(self.n, self.B, 8)
        return self._scr_tab
