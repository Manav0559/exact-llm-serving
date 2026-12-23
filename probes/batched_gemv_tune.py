"""Which launch configuration makes batched_linear (twoclocks/triton_gemv.py) fastest at B = 8?

Sweeps block_n {4, 8, 16} x num_warps {2, 4, 8} x unroll {2, 4} for six Linear shapes. None of these changes
the summation order. Each configuration is first compared bit for bit with F.linear (504 rows; 64 for lm_head),
then timed (CUDA events, median of 50). Prints the fastest exact configuration per shape; check a new winner
again with probes/batched_gemv_check.py.

  python probes/batched_gemv_tune.py             # needs a T4; prints BT lines (JSON)

Results: evidence/r30_stage3_batched_decode_t4.md (sweep), evidence/r31_batched_decode_stress_ab.md (effect on
the round). The chosen values are TUNED in twoclocks/triton_gemv.py.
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
        for bn, nw, J in itertools.product((4, 8, 16), (2, 4, 8), (2, 4)):
            if (fam == "gemvx" and K % (lanes * J)) or (fam == "gemv2t" and 512 % (16 * J)):
                continue
            try:
                diffs = 0
                for _ in range(63 if name != "lm_head" else 8):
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
            _, bn, nw, J = best
            X1 = X8[:1]
            t_b1 = time_ms(lambda: batched_linear(X1, W, bias, fam, block_n=bn, lanes=lanes, num_warps=nw, unroll=J))
            t_c1 = time_ms(lambda: F.linear(X1, W, bias))
            print("BT", json.dumps(dict(linear=name, best=dict(bn=bn, warps=nw, unroll=J, ms_B8=round(best[0], 4),
                                                               speedup_B8=round(t_ref / best[0], 2), ms_B1=round(t_b1, 4),
                                                               ms_cublas_1=round(t_c1, 4)))), flush=True)


if __name__ == "__main__":
    main()
