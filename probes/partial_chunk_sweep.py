"""Is a CUDA-graph runner per exact length worth it for partial prefill chunks (length M < 128)?

For each M, as a first chunk (no past) and as a chunk after 256 tokens of past:
  - lean eager wall ms (synchronized), graph-runner wall ms, bitwise equality of logits + KV;
  - runner capture time (s) and GPU memory added (MiB).

  python probes/partial_chunk_sweep.py           # needs a T4; prints PC lines (JSON)

Result: evidence/r10_r11_fused_partial.md (adopted for M = 2..63; checked by probes/partial_verify.py).
"""
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.graphs import SegmentRunner  # noqa: E402
from twoclocks.lean import LeanQwen2  # noqa: E402
from twoclocks.model import load_target, new_cache  # noqa: E402


def out(tag, **kw):
    print("PC", json.dumps(dict(tag=tag, **kw)), flush=True)


@torch.inference_mode()
def main():
    model = load_target()
    lean = LeanQwen2(model)
    gen = torch.Generator().manual_seed(5)
    past_ids = torch.randint(0, 150000, (256,), generator=gen).tolist()
    for M in (2, 4, 8, 16, 24, 32, 48, 64, 96, 127):
        ids = torch.randint(0, 150000, (M,), generator=gen).tolist()
        torch.cuda.synchronize()
        m0 = torch.cuda.memory_allocated()
        t = time.perf_counter()
        g = SegmentRunner(lean, M)
        torch.cuda.synchronize()
        cap_s = time.perf_counter() - t
        mem = (torch.cuda.memory_allocated() - m0) / 2 ** 20
        for past in (0, 256):
            def mk():
                c = new_cache(model)
                if past:
                    for s in range(0, past, 128):
                        lean.forward(torch.tensor([past_ids[s:s + 128]], device="cuda"), c, need_logits=False)
                return c
            le, gr = [], []
            same = True
            for rep in range(7):
                c1, c2 = mk(), mk()
                torch.cuda.synchronize()
                t = time.perf_counter()
                lg = lean.forward(torch.tensor([ids], device="cuda"), c1)
                torch.cuda.synchronize()
                le.append((time.perf_counter() - t) * 1e3)
                t = time.perf_counter()
                g.run(ids, c2)
                torch.cuda.synchronize()
                gr.append((time.perf_counter() - t) * 1e3)
                same &= torch.equal(lg, g.logits) and all(
                    torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values) for a, b in zip(c1.layers, c2.layers))
            out("sweep", M=M, past=past, lean_ms=round(statistics.median(le[2:]), 2),
                graph_ms=round(statistics.median(gr[2:]), 2), identical=bool(same), capture_s=round(cap_s, 2),
                mem_mib=round(mem, 1))
        del g
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
