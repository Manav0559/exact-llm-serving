"""Where does the time of an exact forward go?

1. Micro: one request, 768-token prompt (6 graph chunks) then 60 graph decodes, through the
   FastExecutor the engine uses. Per forward: host wall time (synchronized) and the GPU kernel time
   from the profiler, split into GEMM / attention / other kernels / memcpy, plus GPU idle inside the
   forward (wall - union of kernel intervals).
2. Replay: the public traces through the optimized engine under the profiler: GPU busy vs idle over the whole
   replay. The profiler itself adds host time; probes/idle_events.py measures idle without it.
3. Clocks: SM clock / power / temperature before and after the sustained run.

Decision rule fixed in advance: if GPU idle plus non-GEMM, non-attention kernel time is under ~10% of
both the chunk and the decode, the forwards are at their exact floor and latency engineering stops.

  python probes/profile_forward.py               # needs a T4; prints PROF lines (JSON)

Trace files go to TC_OUT (default results/prof).
Results: evidence/r7_profile.md; evidence/r27_fprev_stage2_all_shapes.md (after the December speed-ups).
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks import driver  # noqa: E402
from twoclocks.engine import FastExecutor, Req  # noqa: E402
from twoclocks.model import chunk_spans, load_target, new_cache  # noqa: E402

OUT = Path(os.environ.get("TC_OUT", "results/prof"))
GEMM = re.compile(r"gemm|gemv|xmma|cutlass|hgemm|sgemm|s884|s1688|h884|h1688", re.I)
ATTN = re.compile(r"fmha|attention|attn|softmax|efficient", re.I)


def out(tag, **kw):
    print("PROF", json.dumps(dict(tag=tag, **kw)), flush=True)


def gpu_state():
    q = "clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active"
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True)
    return r.stdout.strip()


def kernels(trace_path):
    ev = json.loads(Path(trace_path).read_text())["traceEvents"]
    ks = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    return ks


def union_us(iv):
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(iv):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def split(ks, t0=None, t1=None):
    sel = [k for k in ks if (t0 is None or k["ts"] >= t0) and (t1 is None or k["ts"] <= t1)]
    cat = dict(gemm=0.0, attn=0.0, other=0.0, memcpy=0.0)
    for k in sel:
        name = k.get("name", "")
        if k["cat"] != "kernel":
            cat["memcpy"] += k["dur"]
        elif GEMM.search(name):
            cat["gemm"] += k["dur"]
        elif ATTN.search(name):
            cat["attn"] += k["dur"]
        else:
            cat["other"] += k["dur"]
    busy = union_us([(k["ts"], k["ts"] + k["dur"]) for k in sel])
    return {k: round(v / 1e3, 2) for k, v in cat.items()}, busy / 1e3, len(sel)


@torch.inference_mode()
def micro(model, ex):
    gen = torch.Generator().manual_seed(7)
    prompt = torch.randint(0, 150000, (768,), generator=gen).tolist()
    spans = chunk_spans(len(prompt))

    def one_request(record):
        req = Req("prof", prompt, 61, 0)
        req.cache = new_cache(model)
        walls, kinds = [], []
        tok = None
        for j, (s, e) in enumerate(spans):
            final = j == len(spans) - 1
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.profiler.record_function(f"chunk{j}") if record else _null():
                r = ex.run(req, prompt[s:e], final=final)
                torch.cuda.synchronize()
            walls.append((time.perf_counter() - t) * 1e3)
            kinds.append("chunk_final" if final else "chunk")
            if final:
                tok = int(r.item())
        for i in range(60):
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.profiler.record_function(f"decode{i}") if record else _null():
                tok = int(ex.run(req, [tok]).item())
            walls.append((time.perf_counter() - t) * 1e3)
            kinds.append("decode")
        return walls, kinds

    one_request(False)                                   # warm
    w0, kinds = one_request(False)                       # unprofiled timings
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "micro.json"
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        one_request(True)
    prof.export_chrome_trace(str(path))
    ks = kernels(path)
    ev = json.loads(path.read_text())["traceEvents"]
    marks = sorted([e for e in ev if e.get("ph") == "X" and re.fullmatch(r"(chunk|decode)\d+", e.get("name", ""))
                    and e.get("cat") in ("user_annotation", "gpu_user_annotation")], key=lambda e: e["ts"])
    gpu_marks = [e for e in marks if e.get("cat") == "gpu_user_annotation"] or marks
    rows = {}
    for m in gpu_marks:
        kind = "decode" if m["name"].startswith("decode") else "chunk"
        if m["name"] == f"chunk{len(spans) - 1}":
            kind = "chunk_final"
        cat, busy, n = split(ks, m["ts"], m["ts"] + m["dur"])
        rows.setdefault(kind, []).append(dict(cat, busy=busy, span=m["dur"] / 1e3, kernels=n))
    for kind, rs in rows.items():
        med = {k: round(statistics.median(r[k] for r in rs), 2) for k in rs[0]}
        wall = statistics.median(w for w, k in zip(w0, kinds) if k == kind)
        out("micro", kind=kind, n=len(rs), wall_unprofiled_ms=round(wall, 2), **med,
            idle_in_wall_ms=round(wall - med["busy"], 2))


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def replay(model):
    from twoclocks.variants import make_variant
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from practice import public_inputs
    inputs = public_inputs(Path(__file__).resolve().parents[1] / "public-inputs.json")
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8)
    for w in ("pressure", "burst"):
        make = lambda: make_variant(ctx, "optimized")  # noqa: E731
        driver.warmup(make)
        eng = make()
        path = OUT / f"replay_{w}.json"
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t = time.perf_counter()
            rec = driver.run_replay(eng, inputs[w], pressure=(w == "pressure"))
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t) * 1e3
        prof.export_chrome_trace(str(path))
        ks = kernels(path)
        cat, busy, n = split(ks)
        out("replay", workload=w, wall_ms=round(wall, 1), gpu_busy_ms=round(busy, 1),
            gpu_idle_ms=round(wall - busy, 1), idle_frac=round(1 - busy / wall, 3), kernels=n, **cat,
            steps=rec["steps"], counters={k: v for k, v in eng.counters.items() if not k.startswith("ema")})


def main():
    model = load_target()
    out("gpu_before", state=gpu_state())
    ex = FastExecutor(model, "cuda")
    out("executor", g1=ex.g1 is not None, g128=ex.g128 is not None, graph_error=ex.graph_error)
    micro(model, ex)
    replay(model)
    out("gpu_after", state=gpu_state())


if __name__ == "__main__":
    main()
