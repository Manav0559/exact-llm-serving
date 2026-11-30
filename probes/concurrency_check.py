"""T4 check: can two requests' decodes overlap without changing a single bit?

Variants, each against a solo reference (one decode at a time, runner A, default stream):
  pipelined  : launch A's decode, then B's decode on the same stream, then read both tokens
  two-stream : A on stream 1 and B on stream 2 concurrently (separate runners / static buffers)
Every request keeps its own oracle-shaped forward (B=1, its own KV cache). Adopt only if 0 diffs.
"""
import json
import statistics
import sys
import time

import torch

sys.path.insert(0, "/content/src")
from twoclocks.graphs import SegmentRunner  # noqa: E402
from twoclocks.lean import LeanQwen2  # noqa: E402
from twoclocks.model import chunk_spans, load_target, new_cache  # noqa: E402


@torch.inference_mode()
def main():
    model = load_target()
    lean = LeanQwen2(model)
    rA, rB = SegmentRunner(lean, 1), SegmentRunner(lean, 1)
    g = torch.Generator().manual_seed(7)
    prompts = [torch.randint(0, 150000, (L,), generator=g).tolist() for L in (300, 500, 140, 700, 260, 610, 200, 450)]

    def prefill(p):
        cache = new_cache(model)
        lg = None
        for s, e in chunk_spans(len(p)):
            lg = lean.forward(torch.tensor([p[s:e]], device="cuda"), cache, all_logits=True)
        return cache, int(torch.argmax(lg[0, -1]))

    steps = 16
    # solo reference
    solo = []
    for p in prompts:
        cache, tok = prefill(p)
        rows = []
        for _ in range(steps):
            am = rA.run([tok], cache)
            rows.append(rA.logits[0, -1].clone())
            tok = int(am.item())
        solo.append(rows)
    res = {}
    sA, sB = torch.cuda.Stream(), torch.cuda.Stream()
    for mode in ("pipelined", "two-stream"):
        diffs, n = 0, 0
        caches = [prefill(p) for p in prompts]
        toks = [c[1] for c in caches]
        for step in range(steps):
            for i in range(0, len(prompts), 2):
                ca, cb = caches[i][0], caches[i + 1][0]
                if mode == "pipelined":
                    amA = rA.run([toks[i]], ca)
                    lA = rA.logits[0, -1].clone()
                    amB = rB.run([toks[i + 1]], cb)
                    lB = rB.logits[0, -1].clone()
                else:
                    cur = torch.cuda.current_stream()
                    sA.wait_stream(cur)
                    sB.wait_stream(cur)
                    with torch.cuda.stream(sA):
                        amA = rA.run([toks[i]], ca)
                        lA = rA.logits[0, -1].clone()
                    with torch.cuda.stream(sB):
                        amB = rB.run([toks[i + 1]], cb)
                        lB = rB.logits[0, -1].clone()
                    torch.cuda.synchronize()
                toks[i], toks[i + 1] = int(amA.item()), int(amB.item())
                diffs += int(not torch.equal(lA, solo[i][step])) + int(not torch.equal(lB, solo[i + 1][step]))
                n += 2
        res[mode] = dict(rows=n, diffs=diffs)

    # timing: pair of decodes at ctx ~400
    def bench(mode):
        ca, ta = prefill(prompts[1])
        cb, tb = prefill(prompts[5])
        la, lb = ca.get_seq_length(), cb.get_seq_length()

        def trim():
            for c, L in ((ca, la), (cb, lb)):
                for lay in c.layers:
                    lay.keys, lay.values = lay.keys[:, :, :L], lay.values[:, :, :L]
        ts = []
        for it in range(25):
            torch.cuda.synchronize()
            t = time.perf_counter()
            if mode == "solo-x2":
                rA.run([ta], ca).item()
                rA.run([tb], cb).item()
            elif mode == "pipelined":
                a = rA.run([ta], ca)
                b = rB.run([tb], cb)
                a.item(), b.item()
            else:
                cur = torch.cuda.current_stream()
                sA.wait_stream(cur)
                sB.wait_stream(cur)
                with torch.cuda.stream(sA):
                    a = rA.run([ta], ca)
                with torch.cuda.stream(sB):
                    b = rB.run([tb], cb)
                torch.cuda.synchronize()
                a.item(), b.item()
            ts.append((time.perf_counter() - t) * 1e3)
            trim()
        return round(statistics.median(ts[5:]), 2)
    res["pair_ms"] = {m: bench(m) for m in ("solo-x2", "pipelined", "two-stream")}
    print("TCCONC", json.dumps(res))


if __name__ == "__main__":
    main()
