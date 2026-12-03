"""T4 check (Stage 2): twoclocks.triton_gemv.batched_linear vs stock F.linear at M=1, row by row, bit for bit,
on the real model weights of every decode Linear shape, plus a speed check.

For each Linear (layers 0 and 14: q, k, v, o, gate, up, down) and family in {gemvx, gemv2t}:
  - 20,000 random activation rows (scaled normal, fp16) in batches of B = 1, 2, 4, 8; count rows whose
    batched output differs from F.linear(row) in any bit;
  - time 8 separate F.linear calls vs one batched_linear(B=8) (CUDA events, median of 50).
The family that matches F.linear exactly (0 diffs) is the one to use for that shape; a shape with no exact
family stays on cuBLAS.

  python probes/batched_gemv_check.py          # prints BG lines (JSON)
"""
import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.model import load_target  # noqa: E402
from twoclocks.triton_gemv import batched_linear  # noqa: E402


def out(tag, **kw):
    print("BG", json.dumps(dict(tag=tag, **kw)), flush=True)


def time_ms(fn, reps=50):
    ts = []
    for _ in range(5):
        fn()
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
    gen = torch.Generator(device="cuda").manual_seed(0)
    for li in (0, 14):
        lay = model.model.layers[li]
        a, m = lay.self_attn, lay.mlp
        for name, lin in (("q_proj", a.q_proj), ("k_proj", a.k_proj), ("v_proj", a.v_proj), ("o_proj", a.o_proj),
                          ("gate_proj", m.gate_proj), ("up_proj", m.up_proj), ("down_proj", m.down_proj)):
            W, bias = lin.weight, lin.bias
            K = W.shape[1]
            for fam in ("gemvx", "gemv2t"):
                if (fam == "gemvx" and K % 32) or (fam == "gemv2t" and K % 512):
                    continue
                diffs = rows = 0
                for B in (1, 2, 4, 8):
                    for _ in range(20000 // 4 // B):
                        X = (torch.randn((B, K), device="cuda", generator=gen) * (0.3 + 3 * torch.rand(1, device="cuda",
                                                                                                    generator=gen))).half()
                        yb = batched_linear(X, W, bias, fam)
                        for b in range(B):
                            ref = F.linear(X[b:b + 1], W, bias)[0]
                            diffs += int(not torch.equal(ref, yb[b]))
                            rows += 1
                X8 = torch.randn((8, K), device="cuda", generator=gen).half()
                t_ref = time_ms(lambda: [F.linear(X8[b:b + 1], W, bias) for b in range(8)])
                t_bat = time_ms(lambda: batched_linear(X8, W, bias, fam))
                out("shape", layer=li, linear=name, K=K, N=W.shape[0], family=fam, rows=rows, diff_rows=diffs,
                    ms_8x_cublas=round(t_ref, 3), ms_batched_B8=round(t_bat, 3), speedup=round(t_ref / t_bat, 2))


if __name__ == "__main__":
    main()
