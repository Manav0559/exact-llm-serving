"""Does it matter how the oracle computes the final chunk's logits, and is the engine exact both ways?

1. For prompts of many lengths, compare the last-row logits of a final prefill chunk computed
   (a) with the default Transformers call (lm_head on every row) and (b) with logits_to_keep=1.
   Count bitwise-different rows, first-token differences, and 16-token greedy sequences that differ.
2. With TC_FINAL_LOGITS=last: warmup self-test result and exactness of the optimized engine against
   an oracle using the same convention, on a mixed trace.

  python probes/final_logits_check.py            # needs a T4; prints FL lines (JSON)

Result: evidence/r5_overlap_and_logits.md; probes/logits_flip.py counts token flips on more prompts.
"""
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks import driver  # noqa: E402
from twoclocks.model import load_target, oracle_tokens  # noqa: E402


def out(tag, **kw):
    print("FL", json.dumps(dict(tag=tag, **kw)), flush=True)


@torch.inference_mode()
def main():
    model = load_target()
    rng = random.Random(5)
    lens = [2, 17, 100, 127, 128, 129, 200, 255, 256, 300, 384, 500, 512, 640, 700, 768] * 2
    rows_diff = argmax_diff = seq_diff = 0
    for i, L in enumerate(lens):
        p = [rng.randrange(150000) for _ in range(L)]
        os.environ["TC_FINAL_LOGITS"] = "all"
        a = oracle_tokens(model, p, 16)
        os.environ["TC_FINAL_LOGITS"] = "last"
        b = oracle_tokens(model, p, 16)
        seq_diff += int(a != b)
        argmax_diff += int(a[0] != b[0])
        # direct row comparison on the final chunk
        from twoclocks.model import chunk_spans, new_cache
        c1, c2 = new_cache(model), new_cache(model)
        for s, e in chunk_spans(L):
            x = torch.tensor([p[s:e]], device="cuda")
            r1 = model(input_ids=x, past_key_values=c1, use_cache=True).logits[0, -1]
            r2 = model(input_ids=x, past_key_values=c2, use_cache=True, logits_to_keep=1).logits[0, -1]
        rows_diff += int(not torch.equal(r1, r2))
    out("convention_diff", prompts=len(lens), last_row_bits_differ=rows_diff, first_token_differs=argmax_diff,
        seq16_differs=seq_diff)

    os.environ["TC_FINAL_LOGITS"] = "last"
    from twoclocks.variants import make_variant
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8)
    reqs = []
    for i in range(14):
        L = rng.choice([1, 5, 127, 128, 129, 256, 300, 512, 768])
        reqs.append(dict(request_id=f"r{i}", arrival_ms=rng.choice([0, 0, 50, 200]),
                         prompt_ids=[rng.randrange(150000) for _ in range(L)], output_tokens=rng.randint(1, 24)))
    reqs.append(dict(reqs[3], request_id="rep3"))
    oracle = {r["request_id"]: oracle_tokens(model, r["prompt_ids"], r["output_tokens"]) for r in reqs}
    make = lambda: make_variant(ctx, "optimized")  # noqa: E731
    driver.warmup(make)
    eng = make()
    rec = driver.run_replay(eng, reqs)
    bad = [k for k in oracle if rec["token_ids"][k] != oracle[k]]
    out("engine_last_mode", selftest=eng.counters.get("fast_selftest"), final_logits=eng.counters.get("final_logits"),
        requests=len(reqs), inexact=bad)


if __name__ == "__main__":
    main()
