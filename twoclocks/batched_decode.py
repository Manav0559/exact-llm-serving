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

import torch
import torch.nn.functional as F

from .lean import append_kv, cached_decode_attention

LIN_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class BatchedDecoder:
    def __init__(self, lean, use_triton: bool):
        self.l = lean
        self.use_triton = use_triton
        if use_triton:
            from .triton_gemv import QWEN_DECODE_FAMILY, batched_linear
            self._bl, self._fam = batched_linear, QWEN_DECODE_FAMILY
        self.kv_buf = False                      # set by FastExecutor (same switch as the graph runners)

    def _lin(self, x2d: torch.Tensor, W: torch.Tensor, b: torch.Tensor | None, name: str) -> torch.Tensor:
        """x2d: [B, K] -> [B, N], each row equal to F.linear on that row alone (M=1)."""
        if self.use_triton:
            fam, lanes = self._fam[name]
            return self._bl(x2d.contiguous(), W, b, fam, lanes=lanes)
        B, K = x2d.shape
        return torch.cat([F.linear(x2d[i:i + 1].view(1, 1, K), W, b).view(1, -1) for i in range(B)])

    def _rms_rows(self, h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.l._rms(h[i:i + 1], w) for i in range(h.shape[0])])

    @torch.inference_mode()
    def run(self, caches: list, toks: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance B single-request caches by one token each. Returns (argmax [B] device tensor, logits [B, V])."""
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
