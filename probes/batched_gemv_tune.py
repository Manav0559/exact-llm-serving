"""T4 sweep of launch configurations for twoclocks.triton_gemv.batched_linear (none of them changes the
summation order): block_n x num_warps x unroll (chain steps per load), per decode Linear shape, B = 8.
Each config is first checked bit for bit against F.linear on 2,000 rows (B=8 batches), then timed
(CUDA events, median of 50). Prints the fastest exact config per shape.

  python probes/batched_gemv_tune.py           # prints BT lines (JSON)
"""
import itertools
import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.model import load_target  # noqa: E402
from twoclocks.triton_gemv import QWEN_DECODE_FAMILY, batched_linear  # noqa: E402


def time_ms(fn, reps=50):
    for _ in range(5):
        fn()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


@torch.inference_mode()
def main():
    model = load_target()
    gen = torch.Generator(device="cuda").manual_seed(1)
    lay = model.model.layers[7]
    a, m = lay.self_attn, lay.mlp
    shapes = [("q_proj", a.q_proj.weight, a.q_proj.bias), ("k_proj", a.k_proj.weight, a.k_proj.bias),
              ("o_proj", a.o_proj.weight, None), ("gate_proj", m.gate_proj.weight, None),
              ("down_proj", m.down_proj.weight, None), ("lm_head", model.lm_head.weight, None)]
    for name, W, bias in shapes:
        fam, lanes = QWEN_DECODE_FAMILY[name]
        K = W.shape[1]
        X8 = torch.randn((8, K), device="cuda", generator=gen).half()
        t_ref = time_ms(lambda: [F.linear(X8[b:b + 1], W, bias) for b in range(8)])
        best = None
        for bn, nw, J in itertools.product((4, 8, 16, 32, 64), (1, 2, 4, 8), (1, 2, 4)):
            if (fam == "gemvx" and K % (lanes * J)) or (fam == "gemv2t" and 512 % (16 * J)):
                continue
            try:
                diffs = 0
                for _ in range(250 if name != "lm_head" else 25):
                    X = (torch.randn((8, K), device="cuda", generator=gen) * 2).half()
                    yb = batched_linear(X, W, bias, fam, block_n=bn, lanes=lanes, num_warps=nw, unroll=J)
                    for b in range(8):
                        diffs += int(not torch.equal(F.linear(X[b:b + 1], W, bias)[0], yb[b]))
                t = time_ms(lambda: batched_linear(X8, W, bias, fam, block_n=bn, lanes=lanes, num_warps=nw, unroll=J))
            except Exception as ex:
                print("BT", json.dumps(dict(linear=name, bn=bn, warps=nw, unroll=J, error=type(ex).__name__)), flush=True)
                continue
            print("BT", json.dumps(dict(linear=name, bn=bn, warps=nw, unroll=J, diff_rows=diffs, ms_B8=round(t, 4),
                                        ms_8x_cublas=round(t_ref, 4), speedup=round(t_ref / t, 2))), flush=True)
            if diffs == 0 and (best is None or t < best[0]):
                best = (t, bn, nw, J)
        if best:
            print("BT", json.dumps(dict(linear=name, best=dict(bn=best[1], warps=best[2], unroll=best[3],
                                                               ms_B8=round(best[0], 4), speedup=round(t_ref / best[0], 2)))),
                  flush=True)


if __name__ == "__main__":
    main()
