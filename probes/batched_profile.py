"""Where does the time of one batched decode round go: GPU kernels, host work or idle GPU?

For B in (4, 6, 8), prompts of 400 tokens, after 5 warm rounds:
  - wall ms per round, and GPU ms inside the graph segments (CUDA events);
  - host ms of the per-row KV-append / attention phase (rounds run with the graph replays switched off);
  - GPU kernel ms and the top kernels from the torch profiler; idle = wall - kernel time.

  python probes/batched_profile.py               # needs a T4; prints BP lines (JSON)

Results: evidence/r32_final_reverify_batch_default.md (shipped round), evidence/r33_batched_append_t4.md (branch).
"""
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.engine import FastExecutor, Req  # noqa: E402
from twoclocks.model import chunk_spans, load_target, new_cache  # noqa: E402


def out(tag, **kw):
    print("BP", json.dumps(dict(tag=tag, **kw)), flush=True)


def prefill(ex, model, p):
    r = Req("x", p, 400, 0)
    r.cache = new_cache(model)
    spans = chunk_spans(len(p))
    tok = None
    for j, (s, e) in enumerate(spans):
        tok = ex.run(r, p[s:e], final=(j == len(spans) - 1))
    return r, int(tok.item())


@torch.inference_mode()
def main():
    model = load_target()
    rng = random.Random(5)
    ex = FastExecutor(model, "cuda", batched=True)
    for B in (4, 6, 8):
        reqs = [prefill(ex, model, [rng.randrange(150000) for _ in range(400)]) for _ in range(B)]
        rs = [r for r, _ in reqs]
        toks = [t for _, t in reqs]
        runner = ex.batched.runner(B)
        for _ in range(5):
            am = ex.run_batched(rs, toks)
            toks = [int(x) for x in am.tolist()]
        # timed rounds with CUDA events around every graph segment
        seg_ms = []
        orig_replay = runner._replay

        def replay(i, _o=orig_replay):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            _o(i)
            e.record()
            seg_ms.append((s, e))
        runner._replay = replay
        walls = []
        for _ in range(5):
            torch.cuda.synchronize()
            t = time.perf_counter()
            am = ex.run_batched(rs, toks)
            toks = [int(x) for x in am.tolist()]
            torch.cuda.synchronize()
            walls.append((time.perf_counter() - t) * 1e3)
        torch.cuda.synchronize()
        seg_total = sum(s.elapsed_time(e) for s, e in seg_ms) / 5
        runner._replay = orig_replay
        # host time of the per-row phase alone: time the run with graph replays made no-ops
        noop = lambda i: None  # noqa: E731
        runner._replay = noop
        t = time.perf_counter()
        for _ in range(3):
            runner.run([r.cache for r in rs], toks)
        torch.cuda.synchronize()
        host_rows = (time.perf_counter() - t) * 1e3 / 3
        runner._replay = orig_replay
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            am = ex.run_batched(rs, toks)
            torch.cuda.synchronize()
        top = sorted(((e.key[:60], round(e.device_time_total / 1e3, 2), e.count) for e in prof.key_averages()),
                     key=lambda x: -x[1])[:12]
        gpu_total = sum(e.device_time_total for e in prof.key_averages()) / 1e3
        out("round", B=B, wall_ms=round(statistics.median(walls), 2), gpu_kernel_ms=round(gpu_total, 2),
            graph_segments_gpu_ms=round(seg_total, 2), per_row_phase_host_ms=round(host_rows, 2),
            idle_ms=round(statistics.median(walls) - gpu_total, 2), top_kernels=top)


if __name__ == "__main__":
    main()
