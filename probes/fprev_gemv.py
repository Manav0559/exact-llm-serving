"""Reveal the fp32 summation order of a GEMV (y = W x, one output row = one dot product of length K) by
black-box numerical testing (the FPRev idea, Xie et al., USENIX ATC '25, arXiv 2411.00442).

For a pair of term positions (i, j), choose inputs so that term i = +2^27, term j = -2^27 and every other
term = u = 2^-12 exactly (fp16 x fp16 products are exact in fp32). Any partial sum of up to ~32k units added
to +-2^27 is absorbed (ulp(2^27) = 16), so the output equals u x (number of unit terms NOT inside the
smallest subtree containing both i and j):  out(i, j) / u = n - |LCA(i, j)|.
Collecting |LCA| for enough pairs reconstructs the summation tree.

Batching: x = 2^12 everywhere; each output row carries its own pair through its weights
(W = 2^15 at i, -2^15 at j, 2^-24 (smallest fp16 subnormal) elsewhere), so one call tests one pair per row.
The fp16 output (count x 2^-12 <= 0.5) is exact for up to 2048 probed positions; longer dots are probed on a
subset (other weights 0). If the kernel flushed subnormals, every output would be 0 (checked).

  CPU self-test (synthetic known trees):  python probes/fprev_gemv.py --selftest
  T4:  python probes/fprev_gemv.py --shape k_proj      # prints FP lines (JSON) and saves the LCA matrix
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BIG_W, UNIT_W, X = 2.0 ** 15, 2.0 ** -24, 2.0 ** 12
BIG, UNIT = BIG_W * X, UNIT_W * X          # 2^27 and 2^-12


# ---------------------------------------------------------------- tree reconstruction (pure python)
def build_tree(lca: np.ndarray) -> list:
    """lca[i, j] = number of leaves under the LCA of i and j (i != j). Returns a nested-list binary tree of
    leaf indices, built by agglomeration: repeatedly merge the pair of current clusters whose LCA is
    smallest; the order of merges reproduces the tree (ties merge clusters that share the same LCA)."""
    n = lca.shape[0]
    clusters = {i: (i, frozenset([i])) for i in range(n)}
    while len(clusters) > 1:
        keys = list(clusters)
        best, bi, bj = None, None, None
        for a_i in range(len(keys)):
            for a_j in range(a_i + 1, len(keys)):
                a, b = keys[a_i], keys[a_j]
                la = next(iter(clusters[a][1]))
                lb = next(iter(clusters[b][1]))
                s = lca[la, lb]
                if best is None or s < best:
                    best, bi, bj = s, a, b
        ta, sa = clusters.pop(bi)
        tb, sb = clusters.pop(bj)
        clusters[min(bi, bj)] = ([ta, tb] if min(sa) < min(sb) else [tb, ta], sa | sb)
    return next(iter(clusters.values()))[0]


def tree_eval(tree, v: np.ndarray) -> np.float32:
    """Evaluate a summation tree in fp32 (left operand first)."""
    if isinstance(tree, int):
        return np.float32(v[tree])
    return np.float32(tree_eval(tree[0], v) + tree_eval(tree[1], v))


def lca_from_fn(dot, n: int) -> np.ndarray:
    """dot(terms) -> fp32 sum, for a black-box summation of n given terms. Returns the LCA-size matrix."""
    lca = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(i + 1, n):
            t = np.full(n, UNIT, dtype=np.float32)
            t[i], t[j] = BIG, -BIG
            out = int(round(float(dot(t)) / UNIT))
            lca[i, j] = lca[j, i] = n - out
    return lca


def selftest():
    rng = np.random.default_rng(0)
    # 1) sequential chain, 2) strided per-lane chains + pairwise tree (GPU-like), 3) random tree
    def chain(t):
        s = np.float32(0)
        for x in t:
            s = np.float32(s + x)
        return s

    def lanes(t, L=4):
        parts = [np.float32(0)] * L
        for k, x in enumerate(t):
            parts[k % L] = np.float32(parts[k % L] + x)
        while len(parts) > 1:
            parts = [np.float32(parts[2 * q] + parts[2 * q + 1]) for q in range(len(parts) // 2)]
        return parts[0]

    def rand_tree(idx):
        if len(idx) == 1:
            return idx[0]
        c = rng.integers(1, len(idx))
        return [rand_tree(idx[:c]), rand_tree(idx[c:])]

    n = 16
    rt = rand_tree([int(v) for v in rng.permutation(n)])
    for name, f in (("chain", chain), ("lanes", lanes), ("random", lambda t: tree_eval(rt, t))):
        lca = lca_from_fn(f, n)
        tree = build_tree(lca)
        ok = all(tree_eval(tree, v) == np.float32(f(v)) for v in (rng.standard_normal((200, n)) * 10 ** rng.uniform(
            -3, 3, (200, 1))).astype(np.float32))
        print("selftest", name, "reproduced exactly:", ok)
        assert ok, name


# ---------------------------------------------------------------- GPU probing of F.linear at M=1
SHAPES = {"q_proj": (1536, 1536, True), "k_proj": (1536, 256, True), "o_proj": (1536, 1536, False),
          "gate_proj": (1536, 8960, False), "down_proj": (8960, 1536, False), "lm_head": (1536, 151936, False)}


def probe_gpu(shape: str, subset: int, out_dir: Path):
    import torch
    import torch.nn.functional as F
    K, N, bias = SHAPES[shape]
    dev = "cuda"
    pos = np.arange(min(K, subset))             # probe the first `subset` positions (others weight 0)
    n = len(pos)
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    lca = np.zeros((n, n), dtype=np.int64)
    x = torch.full((1, K), X, dtype=torch.float16, device=dev)
    b = torch.zeros(N, dtype=torch.float16, device=dev) if bias else None
    rows_per_call = N
    with torch.inference_mode():
        for s in range(0, len(pairs), rows_per_call):
            chunk = pairs[s:s + rows_per_call]
            W = torch.zeros((N, K), dtype=torch.float16, device=dev)
            W[: len(chunk), pos] = UNIT_W
            ia = torch.tensor([pos[a] for a, _ in chunk], device=dev)
            ib = torch.tensor([pos[c] for _, c in chunk], device=dev)
            r = torch.arange(len(chunk), device=dev)
            W[r, ia] = BIG_W
            W[r, ib] = -BIG_W
            y = F.linear(x, W, b)[0, : len(chunk)].float().cpu().numpy()
            for (a, c), val in zip(chunk, y):
                lca[a, c] = lca[c, a] = n - int(round(float(val) / UNIT))
    if (lca[np.triu_indices(n, 1)] == n).all():
        print("FP", json.dumps(dict(shape=shape, error="all outputs 0: subnormal units flushed?")), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"lca_{shape}_{n}.npy", lca)
    sizes = sorted(set(lca[np.triu_indices(n, 1)].tolist()))
    print("FP", json.dumps(dict(shape=shape, K=K, N=N, probed=n, pairs=len(pairs), distinct_lca_sizes=sizes[:40],
                                n_sizes=len(sizes))), flush=True)
    return lca


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--shape", default="k_proj", choices=list(SHAPES))
    ap.add_argument("--subset", type=int, default=256, help="positions probed (<= 2048)")
    ap.add_argument("--out", type=Path, default=Path("results/fprev"))
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    probe_gpu(a.shape, a.subset, a.out)


if __name__ == "__main__":
    main()
