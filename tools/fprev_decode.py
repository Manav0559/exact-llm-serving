"""Turn the text output of probes/fprev_gemv.py into merge-list files.

Reads the FP / FPB lines (copied from a notebook or log) and writes merges_<shape>.json:
{"shape", "leaves", "merges": [[l, r], ...], "bias_mode", "sha256", "validate"}.

  python tools/fprev_decode.py LOG.txt [--out evidence/fprev]        # CPU only

The sha256 printed by the probe (over the raw uint16 merge array) must match, else nothing is written.
bias_mode: "leaf" if the bias is a tree leaf (id = K), else the single exact epilogue variant from validation
("post32" / "post16"), "none" for bias-free shapes; null if validation found no exact variant.
Background: evidence/r26_fprev_stage1.md. The committed lists in evidence/fprev/ come from tools/fprev_rebuild.py.
"""
import argparse
import base64
import hashlib
import json
import re
import zlib
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--out", type=Path, default=Path("evidence/fprev"))
    a = ap.parse_args()
    head, val, chunks = {}, {}, {}
    for line in a.log.read_text().splitlines():
        line = line.strip()
        if line.startswith("FP {"):
            d = json.loads(line[3:])
            if d["tag"] == "payload_head":
                head[d["shape"]] = d
            elif d["tag"] == "validate":
                val[d["shape"]] = d
        m = re.match(r"FPB (\w+) (\d+) (\S+)$", line)
        if m:
            chunks.setdefault(m.group(1), {})[int(m.group(2))] = m.group(3)
    a.out.mkdir(parents=True, exist_ok=True)
    for shape, h in head.items():
        parts = chunks.get(shape, {})
        blob = "".join(parts[i] for i in sorted(parts))
        if len(blob) != h["b64_len"] or sorted(parts) != list(range(len(parts))):
            print(shape, "INCOMPLETE payload", len(blob), "of", h["b64_len"])
            continue
        raw = zlib.decompress(base64.b64decode(blob))
        if hashlib.sha256(raw).hexdigest() != h["sha256"]:
            print(shape, "SHA MISMATCH")
            continue
        merges = np.frombuffer(raw, dtype=np.uint16).reshape(-1, 2).astype(int).tolist()
        v = val.get(shape, {})
        exact = v.get("exact", [])
        mode = {"leaf": "leaf", "nobias": "none"}.get(exact[0], exact[0]) if len(exact) == 1 else None
        rec = dict(shape=shape, leaves=h["leaves"], merges=merges, bias_mode=mode, sha256=h["sha256"],
                   validate=v)
        p = a.out / f"merges_{shape}.json"
        p.write_text(json.dumps(rec))
        print(shape, "ok", len(merges), "merges, bias_mode", mode, "->", p)


if __name__ == "__main__":
    main()
