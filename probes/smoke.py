"""First T4 run: does the environment work, how long do forwards take, and does batching change fp16 results?

1. Environment: GPU name/capability, pinned versions.
2. Oracle tokens for every public request (saved as development ground truth).
3. Forward timings: solo decode, solo 128-token chunk, batched decode/prefill.
4. Bit identity: do stock batching, the chunk size or logits_to_keep change the fp16 logits?

  TC_OUT=results/smoke python probes/smoke.py    # needs a T4; run from the repository root

Prints "[name] value" lines and writes smoke.json to TC_OUT (default: Kaggle's /kaggle/working/out).
Its finding (stock batching flips tokens, so every forward must keep the oracle's shape) is the first row of
evidence/INDEX.md; the raw log is not in the repository.
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.model import (CHUNK, TARGET, TARGET_REVISION, argmax_lowest, chunk_spans,  # noqa: E402
                             load_target, new_cache, oracle_tokens)

OUT = Path(os.environ.get("TC_OUT", "/kaggle/working/out"))
OUT.mkdir(parents=True, exist_ok=True)
R = {}


def log(k, v):
    R[k] = v
    print(f"[{k}] {json.dumps(v) if not isinstance(v, str) else v}", flush=True)
    (OUT / "smoke.json").write_text(json.dumps(R, indent=1))


def sync_ms(fn, n=10, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    return round(statistics.median(ts), 3)


def main():
    import transformers
    log("env", dict(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0), cap=list(torch.cuda.get_device_capability(0)),
                    n_gpu=torch.cuda.device_count()))
    t = time.time()
    model = load_target()
    log("load_s", round(time.time() - t, 1))
    log("attn_impl", str(getattr(model.config, "_attn_implementation", "?")))

    from transformers import AutoTokenizer
    sys.path.insert(0, "kit/benchmark")
    from prepare_inputs import prepare
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    inputs = prepare(json.loads(Path("kit/public-workloads.json").read_text()), tok)
    (OUT / "public-inputs.json").write_text(json.dumps(inputs))
    log("eos_id", tok.eos_token_id)

    # oracle tokens for the public traces
    t = time.time()
    oracle = {}
    for fam in ("burst", "pressure"):
        for r in inputs[fam]:
            oracle[r["request_id"]] = oracle_tokens(model, r["prompt_ids"], r["output_tokens"])
    log("oracle_s", round(time.time() - t, 1))
    t = time.time()
    again = {rid: oracle_tokens(model, next(x for f in inputs.values() for x in f if x["request_id"] == rid)["prompt_ids"],
                                len(v)) for rid, v in list(oracle.items())[:6]}
    log("oracle_repeat_identical", all(again[k] == oracle[k] for k in again))
    (OUT / "oracle-public.json").write_text(json.dumps(oracle))

    prompts = [r["prompt_ids"] for r in inputs["burst"]]
    p512 = next(p for p in prompts if len(p) == 512)
    try:
        # timings
        def solo_decode(ctx):
            cache = new_cache(model)
            with torch.inference_mode():
                model(input_ids=torch.tensor([p512[:ctx]], device="cuda"), past_key_values=cache, use_cache=True)
            x = torch.tensor([[11]], device="cuda")

            def f():
                with torch.inference_mode():
                    model(input_ids=x, past_key_values=cache, use_cache=True)
                    for lay in cache.layers:  # undo the append so ctx stays fixed
                        lay.keys, lay.values = lay.keys[:, :, :ctx], lay.values[:, :, :ctx]
            return f

        def chunk_fn(ctx, B=1, L=CHUNK):
            def f():
                cache = new_cache(model)
                with torch.inference_mode():
                    if ctx:
                        model(input_ids=torch.tensor([p512[:ctx]] * B, device="cuda"), past_key_values=cache, use_cache=True)
                    model(input_ids=torch.tensor([p512[ctx:ctx + L]] * B, device="cuda"), past_key_values=cache, use_cache=True)
            return f

        tm = {}
        for ctx in (128, 512):
            tm[f"decode_solo_ctx{ctx}"] = sync_ms(solo_decode(ctx))
        tm["prefill_chunk_ctx0"] = sync_ms(chunk_fn(0))
        tm["prefill_2chunks_ctx128"] = sync_ms(chunk_fn(128))
        tm["prefill_chunk_B2_ctx0"] = sync_ms(chunk_fn(0, B=2))
        tm["prefill_256_ctx0"] = sync_ms(chunk_fn(0, L=256))
        tm["prefill_512_ctx0"] = sync_ms(chunk_fn(0, L=512))

        def batched_decode(B, ctx=128):
            cache = new_cache(model)
            with torch.inference_mode():
                model(input_ids=torch.tensor([p512[:ctx]] * B, device="cuda"), past_key_values=cache, use_cache=True)
            x = torch.tensor([[11]] * B, device="cuda")

            def f():
                with torch.inference_mode():
                    model(input_ids=x, past_key_values=cache, use_cache=True)
                    for lay in cache.layers:
                        lay.keys, lay.values = lay.keys[:, :, :ctx], lay.values[:, :, :ctx]
            return f

        for B in (2, 4, 8):
            tm[f"decode_B{B}_ctx128"] = sync_ms(batched_decode(B))
        # host time per decode: launch only, without waiting for the GPU
        f = solo_decode(128)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(10):
            f()
        host = (time.perf_counter() - t) * 1e2
        torch.cuda.synchronize()
        tm["decode_solo_ctx128_hostloop_ms_per_iter"] = round(host, 3)
        log("timings_ms", tm)
    except Exception as ex:  # keep later probes running
        log('error_section_1', repr(ex))

    try:
        # probe A: does a Linear give the same row when other rows are in the batch?
        g = torch.Generator(device="cuda").manual_seed(0)
        gemm = {}
        lay0 = model.model.layers[0]
        shapes = {"q_proj": lay0.self_attn.q_proj.weight, "k_proj": lay0.self_attn.k_proj.weight,
                  "o_proj": lay0.self_attn.o_proj.weight, "gate_proj": lay0.mlp.gate_proj.weight,
                  "down_proj": lay0.mlp.down_proj.weight, "lm_head": model.lm_head.weight}
        for name, W in shapes.items():
            x = (torch.randn(128, W.shape[1], generator=g, device="cuda") * 0.05).half()
            ref = torch.stack([F.linear(x[i:i + 1], W)[0] for i in range(128)])
            res = {}
            for M in (2, 3, 4, 8, 16, 64, 128):
                y = F.linear(x[:M], W)
                res[M] = int((y != ref[:M]).any(dim=-1).sum().item())
            ref128 = F.linear(x, W)
            res["M128_vs_M127_rows_diff"] = int((F.linear(x[:127], W) != ref128[:127]).any(dim=-1).sum().item())
            gemm[name] = res
        log("gemm_rows_differing_from_M1", gemm)
    except Exception as ex:  # keep later probes running
        log('error_section_2', repr(ex))

    try:
        # probe B: the same for the whole model (equal lengths, no padding), teacher forced
        with torch.inference_mode():
            P = [p[:CHUNK] for p in prompts[:8]]
            steps = 16
            solo_logits = []
            forced = []
            for p in P:
                cache = new_cache(model)
                rows = [model(input_ids=torch.tensor([p], device="cuda"), past_key_values=cache, use_cache=True).logits[0, -1]]
                seq = [argmax_lowest(rows[-1])]
                for _ in range(steps):
                    rows.append(model(input_ids=torch.tensor([[seq[-1]]], device="cuda"), past_key_values=cache,
                                      use_cache=True).logits[0, -1])
                    seq.append(argmax_lowest(rows[-1]))
                solo_logits.append(torch.stack(rows))
                forced.append(seq)
            solo = torch.stack(solo_logits)  # [8, steps+1, V]
            batch_res = {}
            for B in (2, 4, 8):
                cache = new_cache(model)
                out = [model(input_ids=torch.tensor(P[:B], device="cuda"), past_key_values=cache, use_cache=True).logits[:, -1]]
                for s in range(steps):
                    x = torch.tensor([[forced[i][s]] for i in range(B)], device="cuda")
                    out.append(model(input_ids=x, past_key_values=cache, use_cache=True).logits[:, -1])
                bl = torch.stack(out, 1)
                batch_res[B] = dict(
                    prefill_rows_bitdiff=int((bl[:, 0] != solo[:B, 0]).any(-1).sum().item()),
                    decode_rows_bitdiff=int((bl[:, 1:] != solo[:B, 1:]).any(-1).sum().item()),
                    total_rows=B * (steps + 1),
                    argmax_flips=int((bl.argmax(-1) != solo[:B].argmax(-1)).sum().item()),
                    max_abs=float((bl.float() - solo[:B].float()).abs().max().item()))
            log("batch_invariance", batch_res)

            # probe C: chunk size and logits_to_keep on a 512-token prompt
            def final_logits(chunk, keep=None):
                cache = new_cache(model)
                last = None
                for s, e in chunk_spans(len(p512), chunk):
                    kw = {} if keep is None else {"logits_to_keep": keep}
                    last = model(input_ids=torch.tensor([p512[s:e]], device="cuda"), past_key_values=cache,
                                 use_cache=True, **kw).logits[0, -1]
                return last
            ref = final_logits(128)
            log("chunk_invariance", {str(c): bool(torch.equal(final_logits(c), ref)) for c in (64, 256, 512)}
                | {"keep1_vs_default": bool(torch.equal(final_logits(128, keep=1), ref))})

            # probe D: gap between the two largest logits (how easily can a token flip?)
            margins = []
            for p in P:
                cache = new_cache(model)
                lg = model(input_ids=torch.tensor([p], device="cuda"), past_key_values=cache, use_cache=True).logits[0, -1]
                for _ in range(24):
                    top = torch.topk(lg.float(), 2).values
                    margins.append(float(top[0] - top[1]))
                    lg = model(input_ids=torch.tensor([[argmax_lowest(lg)]], device="cuda"), past_key_values=cache,
                               use_cache=True).logits[0, -1]
            ms = sorted(margins)
            log("top2_margin", dict(n=len(ms), zero=sum(m == 0 for m in ms), lt_0_02=sum(m < 0.02 for m in ms),
                                    lt_0_1=sum(m < 0.1 for m in ms), p5=ms[len(ms) // 20]))
    except Exception as ex:  # keep later probes running
        log('error_section_3', repr(ex))

    log("done", True)


if __name__ == "__main__":
    main()
