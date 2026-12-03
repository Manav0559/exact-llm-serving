"""Replay a known fp32 summation order for a GEMV, for many input rows at once (Stage 1 of the exact
batched-decode study, evidence/r25_exact_batched_decode_plan.md).

The order is given as a merge list over K leaves (term positions 0..K-1): merge m creates node K+m as
(left + right) in fp32, left operand first; the last node is the dot product. The fp16 x fp16 products are
exact in fp32, so a GEMV is fully specified by this tree plus where the bias enters (format agreed with the
Stage 1 probe, evidence/fprev/merges_<shape>.json):
  bias_mode "post32": y = fp16(fp32(root) + fp32(bias))
  bias_mode "post16": y = fp16(fp16(root) + bias)            (half add: fp32 math, one rounding)
  bias_mode "leaf"  : the bias is an extra leaf with id K (leaves 0..K, new nodes from K+1)
The final output is always one round-to-nearest-even cast to fp16 (plus the fp16(root) in "post16").

Implementations:
  reference_dot(merges, terms)        numpy, one row: the specification.
  replay(merges, W, X, bias, mode)     torch, all output rows x all input rows; level-parallel (every merge
                                       at the same depth is one vectorised fp32 add). Exact by construction
                                       (each add is a single rounded fp32 add, same operands, same order);
                                       used to validate a revealed order against F.linear. Not fast: a
                                       structured Triton kernel replaces it once the real order is known.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch


def reference_dot(merges: list[tuple[int, int]], terms: np.ndarray) -> np.float32:
    K = len(terms)
    vals = [np.float32(t) for t in terms]
    for a, b in merges:
        vals.append(np.float32(vals[a] + vals[b]))
    assert len(vals) == 2 * K - 1, "a full binary tree over K leaves has K-1 merges"
    return vals[-1]


@lru_cache(maxsize=16)
def _levels(merges: tuple[tuple[int, int], ...], K: int):
    """Group merges by depth so each group only needs nodes from earlier groups."""
    depth = [0] * K
    groups: dict[int, list[int]] = {}
    for m, (a, b) in enumerate(merges):
        d = max(depth[a], depth[b]) + 1
        depth.append(d)
        groups.setdefault(d, []).append(m)
    out = []
    for d in sorted(groups):
        ms = groups[d]
        out.append((torch.tensor([K + m for m in ms]), torch.tensor([merges[m][0] for m in ms]),
                    torch.tensor([merges[m][1] for m in ms])))
    return out


def replay(merges, W: torch.Tensor, X: torch.Tensor, bias: torch.Tensor | None = None,
           bias_mode: str = "post32") -> torch.Tensor:
    """W: [N, K] fp16, X: [B, K] fp16, bias: [N] fp16 or None. Returns [B, N] fp16 with every row's dot
    product summed in the given order."""
    merges = tuple(tuple(m) for m in merges)
    N, K = W.shape
    B = X.shape[0]
    prod = X.float()[:, None, :] * W.float()[None, :, :]          # [B, N, K], exact
    if bias is not None and bias_mode == "leaf":
        prod = torch.cat([prod, bias.float()[None, :, None].expand(B, N, 1)], dim=-1)
        K = K + 1
    assert len(merges) == K - 1, f"merge list has {len(merges)} merges, expected {K - 1}"
    nodes = torch.empty((B, N, 2 * K - 1), dtype=torch.float32, device=W.device)
    nodes[..., :K] = prod
    for dst, a, b in _levels(merges, K):
        dst, a, b = dst.to(W.device), a.to(W.device), b.to(W.device)
        nodes[..., dst] = nodes[..., a] + nodes[..., b]
    y = nodes[..., -1]
    if bias is not None and bias_mode == "post32":
        y = y + bias.float()[None, :]
    elif bias is not None and bias_mode == "post16":
        y = y.to(torch.float16).float() + bias.float()[None, :]
    elif bias is not None and bias_mode != "leaf":
        raise ValueError(bias_mode)
    return y.to(torch.float16)


def load_merges(path) -> tuple[list[tuple[int, int]], str | None]:
    """Read evidence/fprev/merges_<shape>.json (written by the Stage 1 probe): returns (merges, bias_mode)."""
    import json
    d = json.loads(open(path).read())
    return [tuple(m) for m in d["merges"]], d.get("bias_mode")


def chain_merges(K: int) -> list[tuple[int, int]]:
    """((x0 + x1) + x2) + ... : the sequential order, as a merge list."""
    out, cur = [], 0
    for k in range(1, K):
        out.append((cur, k))
        cur = K + len(out) - 1
    return out


def tree_to_merges(tree, K: int) -> list[tuple[int, int]]:
    """Nested-list binary tree of leaf ids (probes/fprev_gemv.build_tree output) -> merge list (post-order)."""
    out: list[tuple[int, int]] = []

    def go(t):
        if isinstance(t, int):
            return t
        a, b = go(t[0]), go(t[1])
        out.append((a, b))
        return K + len(out) - 1
    go(tree)
    return out
