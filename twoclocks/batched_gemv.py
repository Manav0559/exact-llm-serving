"""CPU reference for the batched GEMV kernels: replay a known fp32 summation order for many input rows at once
(evidence/r25_exact_batched_decode_plan.md, r26, r27).

GEMV = matrix-vector product, which is what a Linear layer does for one token. Floating-point addition is
not associative: (a + b) + c and a + (b + c) can round differently. So to get the same bits as cuBLAS we must
add the K products in the same order as cuBLAS. This module describes such an order as data and replays it.
The engine does not use it at run time: triton_gemv.py has the fast kernels. The CPU tests check the orders built
here against the merge lists measured on the T4 (evidence/fprev/).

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
                                       used to validate a measured order against F.linear. Not fast: the
                                       engine uses the Triton kernels of triton_gemv.py.

Merge-list builders for the two orders found on the T4: gemvx_merges and gemv2t_merges.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch


def reference_dot(merges: list[tuple[int, int]], terms: np.ndarray) -> np.float32:
    """Sum one row's fp32 terms in the order given by the merge list."""
    K = len(terms)
    vals = [np.float32(t) for t in terms]
    for a, b in merges:
        vals.append(np.float32(vals[a] + vals[b]))
    assert len(vals) == 2 * K - 1, "a full binary tree over K leaves has K-1 merges"
    return vals[-1]


@lru_cache(maxsize=16)
def _levels(merges: tuple[tuple[int, int], ...], K: int):
    """Group merges by depth so each group only needs nodes from earlier groups. Returns, per depth, the
    tensors (result node ids, left operand ids, right operand ids)."""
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


# ---------------------------------------------------------------- structured orders (GPU GEMV kernels)
def structured_merges(K: int, lanes: int, vec: int = 1, layout: str = "interleave", tree: str = "butterfly",
                      acc_init: str = "first") -> list[tuple[int, int]]:
    """Merge list for the usual GPU GEMV structure: `lanes` threads each accumulate a sequential chain of
    products, then the lane partials are combined by a fixed tree.
      layout "interleave": lane l takes k = blk*lanes*vec + l*vec + v (vec consecutive elements per load);
              "contiguous": lane l takes the contiguous slice [l*K/lanes, (l+1)*K/lanes).
      tree "butterfly": xor-shuffle halving (offset lanes/2, lanes/4, ... 1), lane 0's view;
           "sequential": ((p0 + p1) + p2) + ...
      acc_init "first": the chain starts from its first product (acc = p0; acc += p1 ...);
               "zero" gives the same tree for exact zeros, so only "first" is needed here."""
    assert K % lanes == 0
    per = K // lanes
    if layout == "interleave":
        assert per % vec == 0
        chains = [[blk * lanes * vec + l * vec + v for blk in range(per // vec) for v in range(vec)]
                  for l in range(lanes)]
    else:
        chains = [list(range(l * per, (l + 1) * per)) for l in range(lanes)]
    merges: list[tuple[int, int]] = []

    def new(a, b):
        merges.append((a, b))
        return K + len(merges) - 1
    parts = []
    for ch in chains:
        cur = ch[0]
        for k in ch[1:]:
            cur = new(cur, k)
        parts.append(cur)
    if tree == "butterfly":
        while len(parts) > 1:
            h = len(parts) // 2
            parts = [new(parts[i], parts[i + h]) for i in range(h)]
    else:
        cur = parts[0]
        for p in parts[1:]:
            cur = new(cur, p)
        parts = [cur]
    return merges


def canonical(merges: list[tuple[int, int]], K: int):
    """Order-insensitive canonical form of a summation tree (children sorted), for comparing trees."""
    import sys
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 4 * K + 1000))
    memo: dict[int, tuple] = {}

    def node(i):
        if i < K:
            return i
        if i in memo:
            return memo[i]
        a, b = merges[i - K]
        ca, cb = node(a), node(b)
        key = lambda c: c if isinstance(c, int) else c[2]          # noqa: E731
        t = (ca, cb) if key(ca) <= key(cb) else (cb, ca)
        memo[i] = (t[0], t[1], min(key(t[0]), key(t[1])))
        return memo[i]
    return node(K + len(merges) - 1)


def match_structure(merges: list[tuple[int, int]], K: int) -> list[dict]:
    """Return every structured template that is the same tree as `merges` (up to operand order)."""
    target = canonical(merges, K)
    hits = []
    for lanes in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        if K % lanes:
            continue
        for layout in ("interleave", "contiguous"):
            for vec in ((1, 2, 4, 8) if layout == "interleave" else (1,)):
                if (K // lanes) % vec:
                    continue
                for tree in ("butterfly", "sequential"):
                    if tree == "butterfly" and lanes & (lanes - 1):
                        continue
                    if canonical(structured_merges(K, lanes, vec, layout, tree), K) == target:
                        hits.append(dict(lanes=lanes, vec=vec, layout=layout, tree=tree))
    return hits


def gemv2t_merges(K: int, lanes: int = 16, seg: int = 512) -> list[tuple[int, int]]:
    """cuBLAS gemv2T_kernel_val order recovered on the T4 (evidence r26, r27; q, o, gate and up_proj): K split into
    segments of `seg`; in segment s lane l sums s*seg + l, +lanes, ... (fresh accumulator); per lane the
    segment sums are added in order ((seg0 + seg1) + seg2 ...); then the lane sums are added sequentially."""
    assert K % seg == 0 and seg % lanes == 0
    merges: list[tuple[int, int]] = []

    def new(a, b):
        merges.append((a, b))
        return K + len(merges) - 1
    lane_tot = []
    for l in range(lanes):
        segs = []
        for s in range(K // seg):
            ks = list(range(s * seg + l, (s + 1) * seg, lanes))
            cur = ks[0]
            for k in ks[1:]:
                cur = new(cur, k)
            segs.append(cur)
        cur = segs[0]
        for x in segs[1:]:
            cur = new(cur, x)
        lane_tot.append(cur)
    cur = lane_tot[0]
    for x in lane_tot[1:]:
        cur = new(cur, x)
    return merges


def gemvx_merges(K: int, lanes: int = 32) -> list[tuple[int, int]]:
    """cuBLAS gemvx order recovered on the T4: 32 lanes for k_proj, v_proj and down_proj, 8 for lm_head
    (evidence/r27_fprev_stage2_all_shapes.md). Lane l sums l, l+lanes, ... sequentially; then shuffle-down
    tree (lane l += lane l+lanes/2, then +lanes/4, ... +1); root = lane 0."""
    return structured_merges(K, lanes, 1, "interleave", "butterfly")
