"""In which order does cuBLAS add up the terms of a one-row Linear (a GEMV)?

Finds the fp32 summation order of y = W x (one output row = one dot product of length K) by black-box
numerical tests (the FPRev idea, Xie et al., USENIX ATC '25, arXiv 2411.00442).

For a pair of term positions (i, j), choose inputs so that term i = +2^27, term j = -2^27 and every other
term = u = 2^-12 exactly (fp16 x fp16 products are exact in fp32). Any partial sum of up to ~32k units added
to +-2^27 is absorbed (ulp(2^27) = 16), so the output equals u x (number of unit terms NOT inside the
smallest subtree containing both i and j):  out(i, j) / u = n - |LCA(i, j)|.
Collecting |LCA| for enough pairs reconstructs the summation tree.

Batching: x = 2^12 everywhere; each output row carries its own pair through its weights
(W = 2^15 at i, -2^15 at j, 2^-24 (smallest fp16 subnormal) elsewhere), so one call tests one pair per row.
The fp16 output (count x 2^-12 <= 0.5) is exact for up to 2048 probed positions; longer dots are probed on a
subset (other weights 0). If the kernel flushed subnormals, every output would be 0 (checked).

  python probes/fprev_gemv.py --selftest                             # CPU: recovers known synthetic trees
  python probes/fprev_gemv.py --shape k_proj                         # needs a T4; prints FP / FPB lines
  python probes/fprev_gemv.py --shape down_proj --hyp gemvx:32       # needs a T4; tests a given structure

The LCA matrix is saved under --out; tools/fprev_decode.py turns the printed FPB lines into a merge list.
Results: evidence/r26_fprev_stage1.md (k_proj, q_proj), evidence/r27_fprev_stage2_all_shapes.md (all shapes).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BIG_W, UNIT_W, X = 2.0 ** 15, 2.0 ** -24, 2.0 ** 12
BIG, UNIT = BIG_W * X, UNIT_W * X          # 2^27 and 2^-12


# ---- tree reconstruction (CPU)
def build_merges(lca: np.ndarray):
    """lca[i, j] = number of leaves under the LCA of i and j (i != j). Union-find over pairs in increasing LCA
    size: every union of two different sets is one fp32 add of the summation tree. Returns (merges, bad):
    merges = list of (left_id, right_id) where leaves are 0..n-1 and merge k creates node n+k; bad = number of
    merges whose resulting set size disagrees with the measured LCA size (0 for a consistent binary tree)."""
    n = lca.shape[0]
    iu, ju = np.triu_indices(n, 1)
    sz = lca[iu, ju]
    order = np.argsort(sz, kind="stable")
    parent = list(range(n))
    node = list(range(n))          # root leaf -> tree node id of its set
    size = [1] * n
    merges, bad = [], 0

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for k in order:
        a, b = find(int(iu[k])), find(int(ju[k]))
        if a == b:
            continue
        if size[a] < size[b]:
            a, b = b, a
        merges.append((node[a], node[b]))
        parent[b] = a
        size[a] += size[b]
        node[a] = n + len(merges) - 1
        bad += int(size[a] != int(sz[k]))
        if len(merges) == n - 1:
            break
    return merges, bad


def merges_eval(merges, v: np.ndarray) -> np.ndarray:
    """Evaluate the summation tree in fp32 over the last axis of v (any leading batch shape)."""
    v = np.asarray(v, dtype=np.float32)
    n = v.shape[-1]
    vals = list(np.moveaxis(v, -1, 0))
    for a, b in merges:
        vals.append((vals[a] + vals[b]).astype(np.float32))
    return vals[n + len(merges) - 1] if merges else vals[0]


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
        merges, bad = build_merges(lca)
        V = (rng.standard_normal((200, n)) * 10 ** rng.uniform(-3, 3, (200, 1))).astype(np.float32)
        ok = bad == 0 and all(merges_eval(merges, v) == np.float32(f(v)) for v in V)
        print("selftest", name, "n", n, "reproduced exactly:", ok)
        assert ok, name
    # larger GPU-like case, vectorized: 32 strided lanes (sequential each) + pairwise tree, n = 512
    n, L = 512, 32

    def lanes_vec(T):
        parts = np.zeros((T.shape[0], L), dtype=np.float32)
        for k in range(0, n, L):
            parts = (parts + T[:, k:k + L]).astype(np.float32)
        while parts.shape[1] > 1:
            parts = (parts[:, 0::2] + parts[:, 1::2]).astype(np.float32)
        return parts[:, 0]
    iu, ju = np.triu_indices(n, 1)
    lca = np.zeros((n, n), dtype=np.int64)
    for s0 in range(0, len(iu), 20000):
        a, b = iu[s0:s0 + 20000], ju[s0:s0 + 20000]
        T = np.full((len(a), n), UNIT, dtype=np.float32)
        r = np.arange(len(a))
        T[r, a], T[r, b] = BIG, -BIG
        out = np.rint(lanes_vec(T) / UNIT).astype(np.int64)
        lca[a, b] = lca[b, a] = n - out
    merges, bad = build_merges(lca)
    V = (rng.standard_normal((2000, n)) * 10 ** rng.uniform(-3, 3, (2000, 1))).astype(np.float32)
    ok = bad == 0 and (merges_eval(merges, V) == lanes_vec(V)).all()
    print("selftest lanes32 n", n, "reproduced exactly:", ok)
    assert ok, "lanes32"


# ---- GPU probing of F.linear on one row
SHAPES = {"q_proj": (1536, 1536, True), "k_proj": (1536, 256, True), "o_proj": (1536, 1536, False),
          "gate_proj": (1536, 8960, False), "down_proj": (8960, 1536, False), "lm_head": (1536, 151936, False)}
# expected cuBLAS kernel (substring) and grid x for the oracle's M=1 Linear (evidence r25 Stage 0)
EXPECT = {"k_proj": ("gemvx", 64), "q_proj": ("gemv2T", 192), "o_proj": ("gemv2T", 192),
          "gate_proj": ("gemv2T", 1120), "down_proj": ("gemvx", 384), "lm_head": ("gemvx", 9496)}


def emit(tag, **kw):
    print("FP", json.dumps(dict(tag=tag, **kw)), flush=True)


def kernel_guard(shape, run):
    """Profile one call and check the GEMV kernel name / grid against the oracle's (Stage 0)."""
    import tempfile
    import torch
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run()
        torch.cuda.synchronize()
    path = tempfile.mktemp(suffix=".json")
    prof.export_chrome_trace(path)
    ev = [e for e in json.load(open(path))["traceEvents"] if e.get("cat") == "kernel"]
    ks = [(e["name"], list(e.get("args", {}).get("grid", []))) for e in ev]
    want, gx = EXPECT[shape]
    ok = any(want in nm and g[:1] == [gx] for nm, g in ks)
    emit("kernel", shape=shape, ok=ok, kernels=[(nm[:150], g) for nm, g in ks])
    return ok


def hyp_merges(spec: str, K: int):
    """Merge list (leaves 0..K-1, new nodes K, K+1, ...) of a structure hypothesis (evidence r26):
      gemvx:L        L lanes; lane l chains l, l+L, ... sequentially; then shuffle-down: lane l += lane l+L/2, ..., +1
      gemv2T:L:S     L lanes; K in segments of S; in each segment lane l chains seg+l, +L, ... (fresh accumulator);
                     per lane (seg0 + seg1) + seg2 + ...; then lane sums added in order ((l0 + l1) + l2) + ..."""
    kind, *p = spec.split(":")
    p = [int(v) for v in p]
    merges = []

    def add(a, b):
        merges.append((a, b))
        return K + len(merges) - 1

    def chain(idx):
        acc = idx[0]
        for i in idx[1:]:
            acc = add(acc, i)
        return acc
    if kind == "gemvx":
        L = p[0]
        lane = [chain(list(range(l, K, L))) for l in range(L)]
        off = L // 2
        while off:
            for l in range(off):
                lane[l] = add(lane[l], lane[l + off])
            off //= 2
    elif kind == "gemv2T":
        L, S = p
        per = []
        for l in range(L):
            segs = [chain(list(range(s + l, min(s + S, K), L))) for s in range(0, K, S)]
            acc = segs[0]
            for x in segs[1:]:
                acc = add(acc, x)
            per.append(acc)
        acc = per[0]
        for x in per[1:]:
            acc = add(acc, x)
    else:
        raise ValueError(spec)
    assert len(merges) == K - 1
    return merges


def restricted_lca(merges, K: int, n: int) -> np.ndarray:
    """LCA sizes counted over the probed leaves 0..n-1 only (what a window probe measures)."""
    lca = np.zeros((n, n), dtype=np.int64)
    probed = {i: (np.array([i]) if i < n else np.array([], dtype=int)) for i in range(K)}
    for m, (a, b) in enumerate(merges):
        pa, pb = probed[a], probed[b]
        if len(pa) and len(pb):
            s = len(pa) + len(pb)
            lca[np.ix_(pa, pb)] = s
            lca[np.ix_(pb, pa)] = s
        probed[K + m] = np.concatenate([pa, pb])
        del probed[a], probed[b]
    return lca


def probe_gpu(shape: str, subset: int, out_dir: Path, rows: int, seed: int = 0, hyp: str | None = None):
    import hashlib
    import zlib
    import torch
    import torch.nn.functional as F
    K, N, bias = SHAPES[shape]
    dev = os.environ.get("TC_FPREV_DEV", "cuda")    # "cpu" = code-path dry run only (no guard, other kernels)
    n = min(K, subset)
    assert n <= 2048, "fp16 output exact only up to 2048 probed positions"
    iu, ju = np.triu_indices(n, 1)
    lca = np.zeros((n, n), dtype=np.int64)
    x = torch.full((1, K), X, dtype=torch.float16, device=dev)
    b0 = torch.zeros(N, dtype=torch.float16, device=dev) if bias else None
    if dev == "cuda" and not kernel_guard(shape, lambda: F.linear(x, torch.zeros((N, K), dtype=torch.float16, device=dev), b0)):
        emit("abort", shape=shape, reason="probe call does not hit the oracle's kernel")
        return None

    def run_pairs(A, B, shift):
        """One pair per output row (row = (k + shift) % N); returns the raw unit counts."""
        out = np.empty(len(A), dtype=np.float64)
        for s in range(0, len(A), N):
            a = torch.as_tensor(A[s:s + N], device=dev)
            c = torch.as_tensor(B[s:s + N], device=dev)
            m = len(a)
            r = (torch.arange(m, device=dev) + shift) % N
            W = torch.zeros((N, K), dtype=torch.float16, device=dev)
            W[:, :n] = UNIT_W
            W[r, a] = BIG_W
            W[r, c] = -BIG_W
            y = F.linear(x, W, b0)[0].float()
            out[s:s + m] = (y[r] / UNIT).cpu().numpy()
        return out

    with torch.inference_mode():
        cnt = run_pairs(iu, ju, 0)
        # sanity on every output: finite, integer count of units, within [0, n-2]
        bad = ~np.isfinite(cnt) | (np.abs(cnt - np.rint(cnt)) > 0) | (cnt < 0) | (cnt > n - 2)
        if (np.rint(cnt) == 0).all():
            emit("abort", shape=shape, reason="all outputs 0 (units flushed?)")
            return None
        lca[iu, ju] = lca[ju, iu] = n - np.rint(cnt).astype(np.int64)
        # row independence: re-probe a sample of pairs on shifted output rows
        rng = np.random.default_rng(seed)
        smp = rng.choice(len(iu), size=min(4000, len(iu)), replace=False)
        cnt2 = run_pairs(iu[smp], ju[smp], 101)
        row_diff = int((np.rint(cnt2) != np.rint(cnt[smp])).sum())
        # bias as an extra leaf: x = 1, term i = -2^15, bias = +2^15, units 2^-24 (count exact in fp16 <= 2048)
        lca_bias = None
        if bias:
            x1 = torch.ones((1, K), dtype=torch.float16, device=dev)
            bb = torch.full((N,), 2.0 ** 15, dtype=torch.float16, device=dev)
            cb = np.empty(n, dtype=np.float64)
            for s in range(0, n, N):
                idx = torch.arange(s, min(n, s + N), device=dev)
                m = len(idx)
                W = torch.zeros((N, K), dtype=torch.float16, device=dev)
                W[:, :n] = 2.0 ** -24
                W[torch.arange(m, device=dev), idx] = -2.0 ** 15
                y = F.linear(x1, W, bb)[0, :m].float()
                cb[s:s + m] = (y / 2.0 ** -24).cpu().numpy()
            # units outside LCA(bias, i) = (n - 1) - (|LCA| - 2), |LCA| counting leaves incl. bias and i
            lca_bias = (n + 1) - np.rint(cb).astype(np.int64)
    emit("probe", shape=shape, K=K, N=N, probed=n, pairs=int(len(iu)), bad_outputs=int(bad.sum()),
         row_shift_diffs=row_diff, distinct_lca=len(set(lca[iu, ju].tolist())),
         bias_lca_sizes=(sorted(set(lca_bias.tolist()))[:20] if lca_bias is not None else None))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"lca_{shape}_{n}.npy", lca)
    # tree: the bias is leaf n when it sits inside the tree (LCA with some leaf smaller than the root)
    bias_inside = lca_bias is not None and int(lca_bias.min()) < n + 1
    if bias_inside:
        full = np.zeros((n + 1, n + 1), dtype=np.int64)
        full[:n, :n] = lca
        full[n, :n] = full[:n, n] = lca_bias
        merges, inconsistent = build_merges(full)
    else:
        merges, inconsistent = build_merges(lca)
    emit("tree", shape=shape, merges=len(merges), inconsistent=inconsistent, bias_inside=bias_inside)
    if hyp:
        hm = hyp_merges(hyp, K)
        hl = restricted_lca(hm, K, n)
        diffs = int((hl[iu, ju] != lca[iu, ju]).sum())
        emit("hyp", shape=shape, hyp=hyp, probed=n, lca_pair_diffs=diffs)
        if n < K:
            if diffs or bias_inside:
                emit("note", shape=shape, msg="hypothesis does not match the probed window: no validation")
                return merges
            merges = hm               # validate the full-K hypothesis (window agrees)
    if n < K and not hyp:
        emit("note", shape=shape, msg="subset probe: validation skipped (needs the full K; pass --hyp)")
        return merges
    # validation: replay the tree in fp32 on the GPU vs F.linear, bit for bit after the fp16 cast
    g = torch.Generator(device=dev).manual_seed(seed)
    res = {}
    done = 0
    calls = max(1, rows // N)
    with torch.inference_mode():
        while done < calls:
            nb = max(1, min(16, int(4e7 // (N * K)), calls - done))   # bound the [rows, 2K] fp32 replay buffer
            ws = 10 ** (torch.rand((nb, N, 1), generator=g, device=dev) * 2 - 2.5)
            W = (torch.randn((nb, N, K), generator=g, device=dev) * ws).half()
            xs = 10 ** (torch.rand((nb, 1), generator=g, device=dev) * 2 - 1)
            xx = (torch.randn((nb, K), generator=g, device=dev) * xs).half()
            if (done // 16) % 3 == 2:           # heavy-cancellation batches
                h = K // 2
                xx[:, h:] = xx[:, :h]
                W[:, :, h:] = -W[:, :, :h]
                W[:, :, :8] *= 4
            bz = (torch.randn((nb, N), generator=g, device=dev) * 0.5).half() if bias else None
            ref = torch.stack([F.linear(xx[i:i + 1], W[i], None if bz is None else bz[i])[0] for i in range(nb)])
            P = (W.float() * xx.float()[:, None, :]).reshape(nb * N, K)
            vals = [P[:, k] for k in range(K)]
            if bias_inside:
                vals.append(bz.float().reshape(-1))
            for a, c in merges:
                vals.append(vals[a] + vals[c])
            root = vals[-1]
            variants = {}
            if bias_inside:
                variants["leaf"] = root.half()
            elif bias:
                bf = bz.float().reshape(-1)
                variants["post32"] = (root + bf).half()
                variants["post16"] = (root.half().float() + bf).half()
            else:
                variants["nobias"] = root.half()
            refv = ref.reshape(-1).view(torch.int16)
            for k, v in variants.items():
                res[k] = res.get(k, 0) + int((v.view(torch.int16) != refv).sum())
            del vals, P, W
            done += nb
    emit("validate", shape=shape, rows=calls * N, mismatches=res, exact=[k for k, v in res.items() if v == 0])
    raw = np.asarray(merges, dtype=np.uint16).tobytes()
    blob = base64.b64encode(zlib.compress(raw, 9)).decode()
    emit("payload_head", shape=shape, leaves=n + int(bias_inside), merges=len(merges), b64_len=len(blob),
         sha256=hashlib.sha256(raw).hexdigest())
    for i in range(0, len(blob), 380):
        print(f"FPB {shape} {i // 380:03d} {blob[i:i + 380]}", flush=True)
    return merges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--shape", default="k_proj", choices=list(SHAPES))
    ap.add_argument("--subset", type=int, default=2048, help="positions probed (<= 2048; full K when K <= 2048)")
    ap.add_argument("--rows", type=int, default=1_000_000, help="validation dot products (full-K probes only)")
    ap.add_argument("--out", type=Path, default=Path("results/fprev"))
    ap.add_argument("--hyp", default=None, help="structure hypothesis, e.g. gemvx:32 or gemv2T:16:512 (see hyp_merges)")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    probe_gpu(a.shape, a.subset, a.out, a.rows, hyp=a.hyp)


if __name__ == "__main__":
    main()
