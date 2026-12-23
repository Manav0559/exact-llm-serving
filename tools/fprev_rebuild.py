"""Rebuild the summation trees measured on the T4 (k_proj, q_proj) from their structure and check their sha256.

  python tools/fprev_rebuild.py                  # CPU only; writes evidence/fprev/merges_{k_proj,q_proj}.json
                                                 # if the hashes match the ones printed on the T4

k_proj (gemvx, block 32x4, K=1536): 32 lanes; lane l chains l, l+32, ..., l+1504 sequentially (48 terms);
  then a shuffle-down tree: lane l += lane l+16, +8, +4, +2, +1 (result in lane 0).
q_proj (gemv2T_kernel_val, 128 threads, K=1536): 16 lanes per row; K in 3 segments of 512; in segment s lane l
  chains s*512 + l, +16, ... (32 terms, fresh accumulator); per lane (seg0 + seg1) + seg2; then the 16 lane sums
  are added in order: ((lane0 + lane1) + lane2) + ... + lane15.
Both: the bias is added once after the root in fp32, then one fp16 rounding (bias_mode "post32").
Background: evidence/r26_fprev_stage1.md.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.fprev_gemv import build_merges  # noqa: E402

SHA = {"k_proj": "0e4b92bcd131dc86e2307ff6d3cf7b47eda6514749c38b62b24836a5a22f5a0f",
       "q_proj": "994e036415fdfece4c1740ab28cd4bf21ad96430653010648059888fdaae1b82"}
VALIDATE = {"k_proj": {"rows": 999936, "mismatches": {"post32": 0, "post16": 236920}},
            "q_proj": {"rows": 999936, "mismatches": {"post32": 0, "post16": 235569}}}


class T:
    """Tiny tree builder: nodes are frozensets of leaves; records (A, B) for each add."""
    def __init__(self):
        self.adds = []

    def add(self, a, b):
        self.adds.append((a, b))
        return a | b


def chain(t, idx):
    acc = frozenset([idx[0]])
    for i in idx[1:]:
        acc = t.add(acc, frozenset([i]))
    return acc


def k_proj_tree(K=1536, lanes=32):
    t = T()
    lane = [chain(t, list(range(l, K, lanes))) for l in range(lanes)]
    off = lanes // 2
    while off:
        lane = [t.add(lane[l], lane[l + off]) if l < off else lane[l] for l in range(lanes)]
        off //= 2
    return t


def q_proj_tree(K=1536, lanes=16, seg=512):
    t = T()
    per = []
    for l in range(lanes):
        segs = [chain(t, list(range(s + l, s + seg, lanes))) for s in range(0, K, seg)]
        acc = segs[0]
        for x in segs[1:]:
            acc = t.add(acc, x)
        per.append(acc)
    acc = per[0]
    for x in per[1:]:
        acc = t.add(acc, x)
    return t


def lca_matrix(t, n):
    lca = np.zeros((n, n), dtype=np.int64)
    for a, b in t.adds:
        ia, ib = np.fromiter(a, int), np.fromiter(b, int)
        s = len(a) + len(b)
        lca[np.ix_(ia, ib)] = s
        lca[np.ix_(ib, ia)] = s
    return lca


def main():
    out = ROOT / "evidence" / "fprev"
    out.mkdir(parents=True, exist_ok=True)
    ok_all = True
    for shape, fn in (("k_proj", k_proj_tree), ("q_proj", q_proj_tree)):
        merges, bad = build_merges(lca_matrix(fn(), 1536))
        raw = np.asarray(merges, dtype=np.uint16).tobytes()
        sha = hashlib.sha256(raw).hexdigest()
        ok = bad == 0 and sha == SHA[shape]
        ok_all &= ok
        print(shape, "merges", len(merges), "inconsistent", bad, "sha matches T4:", ok)
        if ok:
            (out / f"merges_{shape}.json").write_text(json.dumps(dict(
                shape=shape, leaves=1536, merges=merges, bias_mode="post32", sha256=sha, validate=VALIDATE[shape],
                source="T4 probe r26 (Colab, torch 2.12.0+cu126, cuBLAS 12.6.4.1); rebuilt from structure, sha-verified")))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
