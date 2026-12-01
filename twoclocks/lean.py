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
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _repeat_kv(h, n_rep):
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


def cached_decode_attention(lay, q, k, v, scaling: float, groups: int):
    """Decode attention (q length 1, no mask, enable_gqa) computed exactly as PyTorch's math SDPA backend
    (aten _scaled_dot_product_attention_math, torch 2.12), with its whole-cache elementwise work cached.

    The math backend does, every decode: qf = q.float() * sf; Ke = repeat_interleave(k.float()) ;
    attn = matmul(qf, Ke^T * sf); attn = _safe_softmax(attn); out = matmul(attn, repeat_interleave(v.float()))
    .to(fp16), with sf = sqrt(scale) in double. Every element of Ke^T * sf and of the expanded V is an
    elementwise function of one cached fp16 value, so the per-layer buffers below hold exactly those
    values; only the new row is converted per decode. The matmuls receive the same values, shapes and
    inner strides (only the batch stride differs: a slice of a larger buffer). Bit-identity on the T4 is
    checked by the warmup self-test (own fallback tier) and probes/dec_attn_check.py.

    lay: the request's cache layer (buffers live on it); k, v: the full cache after this step's append."""
    S = k.shape[-2]
    sf = math.sqrt(scaling)
    nkv, hd = k.shape[1], k.shape[-1]
    nh = nkv * groups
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
    qf = q.float() * sf
    attn = torch.matmul(qf, kx[:, :, :S].transpose(-2, -1))
    attn = torch._safe_softmax(attn, -1)
    return torch.matmul(attn, vx[:, :, :S]).to(q.dtype)


class LeanQwen2:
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

    def _rms(self, x, w):
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(-1, keepdim=True)
        xf = xf * torch.rsqrt(var + self.eps)
        return w * xf.to(x.dtype)

    def _rope(self, pos):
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
            q = (q * cos) + (_rotate_half(q) * sin)
            k = (k * cos) + (_rotate_half(k) * sin)
            k, v = cache.update(k, v, li)
            if not need_logits and li == len(self.layers) - 1:
                return None
            if L == 1 and self.dec_attn:
                o = cached_decode_attention(cache.layers[li], q, k, v, self.scaling, self.groups)
            elif mask is None:
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, scale=self.scaling,
                                                   is_causal=is_causal, enable_gqa=True)
            else:
                o = F.scaled_dot_product_attention(q, _repeat_kv(k, self.groups), _repeat_kv(v, self.groups),
                                                   attn_mask=mask, dropout_p=0.0, scale=self.scaling,
                                                   is_causal=False)
            o = o.transpose(1, 2).contiguous().reshape(1, L, -1).contiguous()
            h = res + F.linear(o, wo)
            res = h
            x = self._rms(h, ln2)
            h = res + F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)
        h = self._rms(h, self.norm_w)
        if not all_logits:
            h = h[:, -1:, :]
        return F.linear(h, self.lm_head)
