"""T4 probe: how often do the two final-chunk logits conventions give different TOKENS?

The oracle commits the first token from the final prefill chunk's logits. Computing lm_head on every row
(default Transformers call) or only on the last row (logits_to_keep=1) changes fp16 bits; the question is
whether that ever changes a greedy token. For N prompts built like the public workloads (text records
repeated to a target length, every length class in 1..768) plus random-token prompts, generate 64 tokens
with the oracle under both conventions and count sequences that differ and the first differing position.

Reporting rule fixed in advance: report the counts; the default stays "all" (the stock call) either way.

  python probes/logits_flip.py [--n 300]     # prints LF lines (JSON)
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kit" / "benchmark"))
from twoclocks.model import TARGET, TARGET_REVISION, load_target, oracle_tokens  # noqa: E402


def out(tag, **kw):
    print("LF", json.dumps(dict(tag=tag, **kw)), flush=True)


def text_pools():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    man = json.loads((ROOT / "kit" / "public-workloads.json").read_text())
    recs = man["records"]
    return [tok.encode(man["common"] + "\n".join(recs[i:] + recs[:i]) + "\nNext entry:", add_special_tokens=False)
            for i in range(len(recs))]


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out_tokens", type=int, default=64)
    a = ap.parse_args()
    model = load_target()
    pools = text_pools()
    rng = random.Random(77)
    lengths = [1, 2, 5, 17, 63, 64, 100, 127, 128, 129, 200, 255, 256, 257, 300, 383, 384, 385, 500, 511, 512, 513,
               600, 639, 640, 641, 700, 767, 768]
    seq_diff = first_tok_diff = 0
    first_pos = []
    examples = []
    for i in range(a.n):
        L = lengths[i % len(lengths)] if i < 2 * len(lengths) else rng.randint(1, 768)
        if i % 5 == 4:
            p = [rng.randrange(150000) for _ in range(L)]
            kind = "random"
        else:
            ids = pools[rng.randrange(len(pools))]
            p = (ids * ((L + len(ids) - 1) // len(ids)))[:L]
            kind = "text"
        os.environ["TC_FINAL_LOGITS"] = "all"
        x = oracle_tokens(model, p, a.out_tokens)
        os.environ["TC_FINAL_LOGITS"] = "last"
        y = oracle_tokens(model, p, a.out_tokens)
        if x != y:
            seq_diff += 1
            pos = next(j for j, (u, v) in enumerate(zip(x, y)) if u != v)
            first_pos.append(pos)
            first_tok_diff += int(pos == 0)
            if len(examples) < 10:
                examples.append(dict(i=i, kind=kind, L=L, pos=pos))
        if (i + 1) % 50 == 0:
            out("progress", done=i + 1, seq_diff=seq_diff)
    os.environ["TC_FINAL_LOGITS"] = "all"
    out("result", prompts=a.n, out_tokens=a.out_tokens, sequences_differ=seq_diff, first_token_differs=first_tok_diff,
        first_diff_positions=first_pos, examples=examples)


if __name__ == "__main__":
    main()
