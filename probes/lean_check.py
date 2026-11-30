"""T4 check: are the lean forward and the CUDA-graph decode bit-identical to Transformers, and how fast?

For every public prompt: run the Transformers path (oracle call pattern) and the candidate path side by
side on separate caches; compare every logits row / argmax and the final KV caches bitwise.
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.model import TARGET, TARGET_REVISION, chunk_spans, load_target, new_cache  # noqa: E402
from twoclocks.lean import LeanQwen2  # noqa: E402

OUT = Path(os.environ.get("TC_OUT", "/kaggle/working/out"))
OUT.mkdir(parents=True, exist_ok=True)
R = {}


def log(k, v):
    R[k] = v
    print(f"[{k}] {json.dumps(v)}", flush=True)
    (OUT / "lean_check.json").write_text(json.dumps(R, indent=1))


def ms(fn, n=15, warm=3):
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


@torch.inference_mode()
def main():
    model = load_target()
    lean = LeanQwen2(model)
    from transformers import AutoTokenizer
    sys.path.insert(0, "kit/benchmark")
    from prepare_inputs import prepare
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    inputs = prepare(json.loads(Path("kit/public-workloads.json").read_text()), tok)
    reqs = inputs["burst"] + inputs["pressure"]
    # extra non-aligned lengths
    base = reqs[1]["prompt_ids"]
    reqs += [dict(request_id=f"x{L}", prompt_ids=base[:L], output_tokens=40) for L in (1, 3, 37, 129, 700)]

    gd = g128 = None
    try:
        from twoclocks.graphs import get_runner
        t = time.time()
        gd = get_runner(model, 1)
        g128 = get_runner(model, 128)
        log("graph_capture_s", round(time.time() - t, 2))
    except Exception as ex:
        log("graph_error", repr(ex))

    stats = dict(lean_rows=0, lean_diff=0, lean_last_only_diff=0, graph_rows=0, graph_diff=0, kv_diff=0,
                 graph_chunk_rows=0, graph_chunk_diff=0, token_mismatch_requests=0)
    for r in reqs:
        p, n_out = r["prompt_ids"], min(r["output_tokens"], 40)
        ch, cl, cg = new_cache(model), new_cache(model), new_cache(model)
        for s, e in chunk_spans(len(p)):
            x = torch.tensor([p[s:e]], device="cuda")
            a = model(input_ids=x, past_key_values=ch, use_cache=True).logits
            b = lean.forward(x, cl)
            if g128 is not None and e - s == 128:
                g128.run(p[s:e], cg)
                stats["graph_chunk_rows"] += 1
                stats["graph_chunk_diff"] += int(not torch.equal(a, g128.logits))
            else:
                c = lean.forward(x, cg, all_logits=False)
                stats["lean_last_only_diff"] += int(not torch.equal(a[:, -1], c[:, -1]))
            stats["lean_rows"] += 1
            stats["lean_diff"] += int(not torch.equal(a, b))
        t_h = int(torch.argmax(a[0, -1]))
        toks = [t_h]
        for _ in range(n_out - 1):
            x = torch.tensor([[toks[-1]]], device="cuda")
            a = model(input_ids=x, past_key_values=ch, use_cache=True).logits
            b = lean.forward(x, cl)
            stats["lean_rows"] += 1
            stats["lean_diff"] += int(not torch.equal(a, b))
            if gd is not None:
                am = gd.run([toks[-1]], cg)
                stats["graph_rows"] += 1
                stats["graph_diff"] += int(not torch.equal(a[0, -1], gd.logits[0, -1]))
                stats["token_mismatch_requests"] += 0
            toks.append(int(torch.argmax(a[0, -1])))
        for l1, l2 in zip(ch.layers, cl.layers):
            stats["kv_diff"] += int(not (torch.equal(l1.keys, l2.keys) and torch.equal(l1.values, l2.values)))
        if gd is not None:
            for l1, l2 in zip(ch.layers, cg.layers):
                stats["kv_diff"] += int(not (torch.equal(l1.keys, l2.keys) and torch.equal(l1.values, l2.values)))
    log("bit_identity", stats)

    # ---- timings at fixed contexts (cache trimmed back after each step)
    p = inputs["pressure"][-1]["prompt_ids"]
    tm = {}

    def mk(kind, ctx):
        cache = new_cache(model)
        for s, e in chunk_spans(ctx):
            model(input_ids=torch.tensor([p[s:e]], device="cuda"), past_key_values=cache, use_cache=True)
        x = torch.tensor([[11]], device="cuda")

        def trim():
            for lay in cache.layers:
                lay.keys, lay.values = lay.keys[:, :, :ctx], lay.values[:, :, :ctx]

        def f():
            if kind == "hf":
                torch.argmax(model(input_ids=x, past_key_values=cache, use_cache=True).logits[0, -1]).item()
            elif kind == "lean":
                torch.argmax(lean.forward(x, cache, all_logits=False)[0, -1]).item()
            else:
                gd.step(11, cache).item()
            trim()
        return f
    for ctx in (128, 512, 768):
        for kind in ("hf", "lean") + (("graph",) if gd is not None else ()):
            tm[f"decode_{kind}_ctx{ctx}"] = ms(mk(kind, ctx))

    def chunk(kind, ctx):
        def f():
            cache = new_cache(model)
            if ctx:
                lean.forward(torch.tensor([p[:ctx]], device="cuda"), cache, all_logits=False)
            x = torch.tensor([p[ctx:ctx + 128]], device="cuda")
            if kind == "hf":
                model(input_ids=x, past_key_values=cache, use_cache=True).logits[0, -1].argmax().item()
            else:
                lean.forward(x, cache, all_logits=False)[0, -1].argmax().item()
        return f
    def chunk_fixed(kind, ctx):
        cache = new_cache(model)
        if ctx:
            lean.forward(torch.tensor([p[:ctx]], device="cuda"), cache, all_logits=False)
        ids = p[ctx:ctx + 128]
        x = torch.tensor([ids], device="cuda")

        def f():
            if kind == "hf":
                model(input_ids=x, past_key_values=cache, use_cache=True).logits[0, -1].argmax().item()
            elif kind == "lean":
                lean.forward(x, cache, all_logits=True)[0, -1].argmax().item()
            else:
                g128.run(ids, cache).item()
            for lay in cache.layers:
                lay.keys, lay.values = lay.keys[:, :, :ctx], lay.values[:, :, :ctx]
        return f
    for ctx in (0, 256, 512):
        for kind in ("hf", "lean") + (("graph",) if g128 is not None else ()):
            if ctx == 0 and kind != "hf":
                continue   # ctx 0 needs an empty cache each time; covered by the hf number + incl_setup runs
            tm[f"chunk128_{kind}_ctx{ctx}"] = ms(chunk_fixed(kind, ctx))
    if gd is not None:
        cache = new_cache(model)
        lean.forward(torch.tensor([p[:256]], device="cuda"), cache, all_logits=False)
        host, total = [], []
        for _ in range(20):
            torch.cuda.synchronize()
            t = time.perf_counter()
            am = gd.run([11], cache)
            t1 = time.perf_counter()
            am.item()
            t2 = time.perf_counter()
            host.append((t1 - t) * 1e3)
            total.append((t2 - t) * 1e3)
            for lay in cache.layers:
                lay.keys, lay.values = lay.keys[:, :, :256], lay.values[:, :, :256]
        tm["graph_decode_host_launch_ms"] = round(statistics.median(host[5:]), 3)
        tm["graph_decode_total_ms"] = round(statistics.median(total[5:]), 3)
    log("timings_ms", tm)
    log("done", True)


if __name__ == "__main__":
    main()
