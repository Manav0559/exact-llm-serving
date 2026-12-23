"""Lean single-request Qwen2 forward that issues the same tensor ops as Transformers 5.15.1.

Why: the Transformers forward spends much of a decode step in Python (decorators, kwargs, mask
construction, output dataclasses). This module calls the same kernels in the same order on the same
weights and the same DynamicCache, so logits are bit-identical (verified by probes/lean_check.py on
the T4) while the host overhead drops.

Op-for-op mirror of modeling_qwen2.py + integrations/sdpa_attention.py for batch size 1:
  RMSNorm   : x.float(); pow(2).mean(-1); x*rsqrt(var+eps); weight * x.half()
  RoPE      : cos/sin from (inv_freq @ positions) in fp32 -> fp16; q*cos + rotate_half(q)*sin
  attention : decode (q=1) and first chunk -> no mask, enable_gqa=True (is_causal only when q>1);
              later chunks -> bool causal mask [1,1,q,kv], repeat_kv, is_causal=False
  MLP       : down(silu(gate(x)) * up(x)); residual adds in fp16

The order of these operations and the dtype of every intermediate result are part of the exactness: a
mathematically equal formula can round differently in fp16 / fp32.

The module also holds three helpers that avoid redoing whole-cache work on every forward and give the same
bits: append_kv, cached_decode_attention and cached_chunk_kv. They keep their buffers on the request's
cache layer (lay._tc_kv, lay._tc_dec, lay._tc_chk), so the buffers disappear with the request.

Shapes: q [1, heads, L, head_dim]; k, v [1, kv_heads, S, head_dim], where L = tokens in this forward and
S = tokens in the cache after it. Qwen2.5-1.5B has fewer kv heads than query heads (grouped-query
attention), so each kv head serves `groups` query heads.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _rotate_half(x):
    """Split the last dim in halves (x1, x2) and return (-x2, x1), as Transformers does for RoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _repeat_kv(h, n_rep):
    """Repeat every kv head n_rep times in a row: [b, kvh, s, d] -> [b, kvh * n_rep, s, d]."""
    b, kvh, s, d = h.shape
    if n_rep == 1:
        return h
    return h[:, :, None, :, :].expand(b, kvh, n_rep, s, d).reshape(b, kvh * n_rep, s, d)


DEC_ATTN_GROW = 64          # buffer rows added beyond the current length on (re)allocation


def math_sdpa_available() -> bool:
    """The cached decode attention mirrors the math SDPA backend with fp32 upcast; it is only valid
    while PyTorch upcasts fp16 inputs there (fp16_bf16_reduction_math_sdp_allowed() is False)."""
    f = getattr(torch.backends.cuda, "fp16_bf16_reduction_math_sdp_allowed", None)
    return f is not None and not f()


def cached_decode_attention(lay, q, k, v, scaling: float, groups: int, qf=None):
    """Decode attention (q length 1, no mask, enable_gqa) computed exactly as PyTorch's math SDPA backend
    (aten _scaled_dot_product_attention_math, torch 2.12), with its whole-cache elementwise work cached.

    The math backend does, every decode: qf = q.float() * sf; Ke = repeat_interleave(k.float()) ;
    attn = matmul(qf, Ke^T * sf); attn = _safe_softmax(attn); out = matmul(attn, repeat_interleave(v.float()))
    .to(fp16), with sf = sqrt(scale) in double. Every element of Ke^T * sf and of the expanded V is an
    elementwise function of one cached fp16 value, so the per-layer buffers below hold exactly those
    values; only the new row is converted per decode. The matmuls receive the same values, shapes and
    inner strides (only the batch stride differs: a slice of a larger buffer). Bit-identity on the T4 is
    checked by the warmup self-test (own fallback tier) and probes/dec_attn_check.py.

    lay: the request's cache layer (buffers live on it); k, v: the full cache after this step's append;
    qf: q.float() * sf if the caller already has it, else None.
    Buffer state lay._tc_dec = [K buffer, V buffer, rows filled], fp32, already expanded to all query heads."""
    S = k.shape[-2]
    sf = math.sqrt(scaling)
    nkv, hd = k.shape[1], k.shape[-1]
    nh = nkv * groups
    # Usable only if it holds exactly the S-1 earlier rows and has room for one more.
    st = getattr(lay, "_tc_dec", None)
    if st is None or st[2] != S - 1 or st[0].shape[2] < S:
        cap = S + DEC_ATTN_GROW
        kx = torch.empty(1, nh, cap, hd, dtype=torch.float32, device=k.device)
        vx = torch.empty(1, nh, cap, hd, dtype=torch.float32, device=k.device)
        if st is not None and st[2] == S - 1:                 # grow: copy the rows already built
            kx[:, :, :S - 1].copy_(st[0][:, :, :S - 1])
            vx[:, :, :S - 1].copy_(st[1][:, :, :S - 1])
            n = S - 1
        else:                                                 # (re)build from the fp16 cache
            kx[:, :, :S].copy_(k.float().repeat_interleave(groups, dim=-3) * sf)
            vx[:, :, :S].copy_(v.float().repeat_interleave(groups, dim=-3))
            n = S
        st = [kx, vx, n]
        lay._tc_dec = st
    kx, vx, n = st
    if n == S - 1:                                            # append the new row
        kr = kx[0, :, S - 1, :].view(nkv, groups, hd)
        kr.copy_(k[0, :, S - 1, :].view(nkv, 1, hd).expand(nkv, groups, hd))
        kr.mul_(sf)
        vx[0, :, S - 1, :].view(nkv, groups, hd).copy_(v[0, :, S - 1, :].view(nkv, 1, hd).expand(nkv, groups, hd))
        st[2] = S
    if qf is None:                                            # q.float() * sf (elementwise; may be precomputed)
        qf = q.float() * sf
    attn = torch.matmul(qf, kx[:, :, :S].transpose(-2, -1))
    attn = torch._safe_softmax(attn, -1)
    return torch.matmul(attn, vx[:, :, :S]).to(q.dtype)


KV_GROW = 256              # rows added beyond the current length when a KV buffer is (re)allocated


def append_kv(lay, k_new, v_new):
    """Append this forward's K/V rows to a cache layer without copying the whole cache.

    DynamicCache appends with torch.cat, which copies every existing row each step. Here each layer owns a
    preallocated buffer; the new rows are copied in and lay.keys / lay.values become views of the first S
    rows. Values are pure copies, so they are bit-identical. Buffer state lay._tc_kv = [K buffer, V buffer,
    rows filled]. Ownership rules keep shared prefixes safe:
      - the buffer is used in place only if lay.keys is still the view this function produced (same data
        pointer and length); otherwise (fresh layer, prefix-restored layer, follower detach, or a lean path
        that appended with torch.cat) a new private buffer is allocated and the current rows are copied;
      - views handed to PrefixStore stay valid: later appends write only rows beyond them, and growth
        allocates a new buffer instead of moving the old one."""
    S0, L = lay.keys.shape[-2], k_new.shape[-2]
    S = S0 + L
    st = getattr(lay, "_tc_kv", None)
    if (st is None or st[2] != S0 or st[0].shape[2] < S or lay.keys.data_ptr() != st[0].data_ptr()
            or lay.values.data_ptr() != st[1].data_ptr()):
        b, h, _, d = lay.keys.shape
        kb = torch.empty(b, h, S + KV_GROW, d, dtype=lay.keys.dtype, device=lay.keys.device)
        vb = torch.empty(b, h, S + KV_GROW, d, dtype=lay.values.dtype, device=lay.values.device)
        kb[:, :, :S0].copy_(lay.keys)
        vb[:, :, :S0].copy_(lay.values)
        st = [kb, vb, S0]
        lay._tc_kv = st
    kb, vb = st[0], st[1]
    kb[:, :, S0:S].copy_(k_new)
    vb[:, :, S0:S].copy_(v_new)
    st[2] = S
    lay.keys = kb[:, :, :S]
    lay.values = vb[:, :, :S]
    return lay.keys, lay.values


def cached_chunk_kv(lay, k, v, L: int, groups: int):
    """Masked prefill chunk (past > 0): the reference passes repeat_kv(k), repeat_kv(v) (fp16 copies of the
    whole cache, expanded to the query heads) to SDPA. Keep those expanded copies per layer and append only
    this chunk's L rows (pure copies, so every value is identical). Returns [1, nh, S, hd] views of the
    buffers; only the head/batch strides differ from the reference's fresh tensors.
    k, v: the full fp16 cache after this chunk's append.
    Off by default: exact, but no measurable gain (evidence/r9_chunk_kv.md)."""
    S = k.shape[-2]
    nkv, hd = k.shape[1], k.shape[-1]
    nh = nkv * groups
    st = getattr(lay, "_tc_chk", None)
    if st is None or st[2] != S - L or st[0].shape[2] < S:
        cap = S + 128 * 2
        kh = torch.empty(1, nh, cap, hd, dtype=k.dtype, device=k.device)
        vh = torch.empty(1, nh, cap, hd, dtype=v.dtype, device=v.device)
        if st is not None and st[2] == S - L:
            kh[:, :, :S - L].copy_(st[0][:, :, :S - L])
            vh[:, :, :S - L].copy_(st[1][:, :, :S - L])
            n = S - L
        else:
            kh[:, :, :S].copy_(_repeat_kv(k, groups))
            vh[:, :, :S].copy_(_repeat_kv(v, groups))
            n = S
        st = [kh, vh, n]
        lay._tc_chk = st
    kh, vh, n = st
    if n == S - L:
        kh[:, :, S - L:S].view(1, nkv, groups, L, hd).copy_(k[:, :, S - L:S, None].transpose(2, 3).expand(1, nkv, groups, L, hd))
        vh[:, :, S - L:S].view(1, nkv, groups, L, hd).copy_(v[:, :, S - L:S, None].transpose(2, 3).expand(1, nkv, groups, L, hd))
        st[2] = S
    return kh[:, :, :S], vh[:, :, :S]


class LeanQwen2:
    """Direct references to the model's weights plus the lean forward. It copies no weights and keeps no request
    state, so one instance per process is shared by every engine and graph runner.
    Only full attention is supported (no sliding-window layers)."""

    def __init__(self, model):
        cfg = model.config
        assert all(t == "full_attention" for t in getattr(cfg, "layer_types", ["full_attention"])), "sliding layers"
        self.model = model
        self.eps = cfg.rms_norm_eps
        self.hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.nh, self.nkv = cfg.num_attention_heads, cfg.num_key_value_heads
        self.groups = self.nh // self.nkv
        self.scaling = self.hd ** -0.5
        rot = model.model.rotary_emb
        self.inv_freq, self.attn_scaling = rot.inv_freq, rot.attention_scaling
        self.embed = model.model.embed_tokens.weight
        self.norm_w = model.model.norm.weight
        self.lm_head = model.lm_head.weight
        self.layers = []
        for lay in model.model.layers:
            a, m = lay.self_attn, lay.mlp
            self.layers.append((lay.input_layernorm.weight, a.q_proj.weight, a.q_proj.bias, a.k_proj.weight,
                                a.k_proj.bias, a.v_proj.weight, a.v_proj.bias, a.o_proj.weight,
                                lay.post_attention_layernorm.weight, m.gate_proj.weight, m.up_proj.weight,
                                m.down_proj.weight))
        self.dtype = self.embed.dtype
        self.dec_attn = False         # cached decode attention (set by FastExecutor)
        self.chunk_kv = False         # cached expanded K/V for masked prefill chunks (set by FastExecutor)
        self.fused = frozenset()      # fused elementwise ops in use: subset of {rms, rope, act} (set by FastExecutor)

    # _rms, _apply_rope and _act take the fused kernels (twoclocks/fused.py) or the eager ops, same bits either
    # way. Graph runners pass their own `fused` set, because a captured graph must keep the set it was made with.
    def _rms(self, x, w, fused: frozenset | None = None):
        if "rms" in (self.fused if fused is None else fused):
            from . import fused as fk
            return fk.rms(x, w, self.eps)
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(-1, keepdim=True)
        xf = xf * torch.rsqrt(var + self.eps)
        return w * xf.to(x.dtype)

    def _apply_rope(self, x, cos, sin, fused: frozenset | None = None):
        if "rope" in (self.fused if fused is None else fused):
            from . import fused as fk
            return fk.rope(x, cos, sin)
        return (x * cos) + (_rotate_half(x) * sin)

    def _act(self, g, u, fused: frozenset | None = None):
        if "act" in (self.fused if fused is None else fused):
            from . import fused as fk
            return fk.silu_mul(g, u)
        return F.silu(g) * u

    def _rope(self, pos):
        """cos and sin tables for the positions `pos` [B, L]: each [B, L, head_dim], computed in fp32 and then
        rounded to the model dtype, as Transformers does."""
        inv = self.inv_freq[None, :, None].float().expand(pos.shape[0], -1, 1).to(pos.device)
        p = pos[:, None, :].float()
        freqs = (inv.float() @ p.float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attn_scaling
        sin = emb.sin() * self.attn_scaling
        return cos.to(dtype=self.dtype), sin.to(dtype=self.dtype)

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, cache, all_logits: bool = True, need_logits: bool = True):
        """ids: [1, L] long. Updates `cache` (a DynamicCache). Returns logits [1, L or 1, V].
        need_logits=False (a non-final prefill chunk): stop right after the last layer's KV append and
        return None. KV depends only on each layer's input, so the cache is identical; the skipped
        work (last layer's attention + MLP, final norm, lm_head) only produces discarded logits."""
        L = ids.shape[1]
        past = cache.get_seq_length()
        dev = ids.device
        pos = (torch.arange(L, device=dev) + past).unsqueeze(0)
        h = F.embedding(ids, self.embed)
        cos, sin = self._rope(pos)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        # Mask [1, 1, L, S]: row i may look at every cached position up to its own.
        if L > 1 and past > 0:
            kv = past + L
            mask = (torch.arange(kv, device=dev)[None, :] <= pos[0][:, None]).view(1, 1, L, kv)
        else:
            mask = None
        is_causal = L > 1 and mask is None
        shape = (1, L, -1, self.hd)
        for li, (ln1, wq, bq, wk, bk, wv, bv, wo, ln2, wg, wu, wd) in enumerate(self.layers):
            res = h
            x = self._rms(h, ln1)
            q = F.linear(x, wq, bq).view(shape).transpose(1, 2)
            k = F.linear(x, wk, bk).view(shape).transpose(1, 2)
            v = F.linear(x, wv, bv).view(shape).transpose(1, 2)
            q = self._apply_rope(q, cos, sin)
            k = self._apply_rope(k, cos, sin)
            k, v = cache.update(k, v, li)
            if not need_logits and li == len(self.layers) - 1:
                return None
            if L == 1 and self.dec_attn:
                o = cached_decode_attention(cache.layers[li], q, k, v, self.scaling, self.groups)
            elif mask is None:
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, scale=self.scaling,
                                                   is_causal=is_causal, enable_gqa=True)
            else:
                ke, ve = (cached_chunk_kv(cache.layers[li], k, v, L, self.groups) if self.chunk_kv
                          else (_repeat_kv(k, self.groups), _repeat_kv(v, self.groups)))
                o = F.scaled_dot_product_attention(q, ke, ve,
                                                   attn_mask=mask, dropout_p=0.0, scale=self.scaling,
                                                   is_causal=False)
            o = o.transpose(1, 2).contiguous().reshape(1, L, -1).contiguous()
            h = res + F.linear(o, wo)
            res = h
            x = self._rms(h, ln2)
            h = res + F.linear(self._act(F.linear(x, wg), F.linear(x, wu)), wd)
        h = self._rms(h, self.norm_w)
        if not all_logits:
            h = h[:, -1:, :]
        return F.linear(h, self.lm_head)
