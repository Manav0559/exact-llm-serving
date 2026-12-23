"""Can a prefill chunk and decodes overlap on two CUDA streams, exactly, and does that shorten a round?

Runs one 128-token prefill chunk (stream S1) with 1-4 single-request decodes (stream S2). Every forward keeps
its oracle shape (one request, its own KV cache, same kernels); only the timing on the GPU changes. Checks,
against solo runs on the default stream:
  - each decode's full logits row is bit-identical (teacher-forced with the solo tokens)
  - the chunk request's KV cache (all layers) and final-chunk logits are bit-identical
across 12 repetitions with varied launch order, decoder count, stream priority and host jitter.
Then times a "round" (k decodes + one chunk): sequential vs overlapped.

  python probes/overlap_check.py                 # needs a T4; prints OVL lines (JSON)

Result: evidence/r5_overlap_and_logits.md (exact, only 3-5 ms saved per round, not adopted).
"""
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.graphs import SegmentRunner  # noqa: E402
from twoclocks.lean import LeanQwen2  # noqa: E402
from twoclocks.model import chunk_spans, load_target, new_cache  # noqa: E402

DEC_LENS = (300, 520, 140, 700)
CHUNK_LEN = 768
STEPS = 6                      # number of 128-token chunks in the chunk request


def out(tag, **kw):
    print("OVL", json.dumps(dict(tag=tag, **kw)), flush=True)


@torch.inference_mode()
def main():
    model = load_target()
    lean = LeanQwen2(model)
    g1, g128 = SegmentRunner(lean, 1), SegmentRunner(lean, 128)
    gen = torch.Generator().manual_seed(11)
    dprompts = [torch.randint(0, 150000, (L,), generator=gen).tolist() for L in DEC_LENS]
    cprompt = torch.randint(0, 150000, (CHUNK_LEN,), generator=gen).tolist()
    spans = chunk_spans(CHUNK_LEN)

    def prefill(p):
        cache = new_cache(model)
        lg = None
        for s, e in chunk_spans(len(p)):
            lg = lean.forward(torch.tensor([p[s:e]], device="cuda"), cache, all_logits=True)
        return cache, int(torch.argmax(lg[0, -1]))

    # solo references (default stream, one forward at a time)
    dref_logits, dref_toks = [], []
    for p in dprompts:
        cache, tok = prefill(p)
        rows, toks = [], [tok]
        for _ in range(STEPS):
            am = g1.run([toks[-1]], cache)
            rows.append(g1.logits[0, -1].clone())
            toks.append(int(am.item()))
        dref_logits.append(rows)
        dref_toks.append(toks)
    ccache = new_cache(model)
    for j, (s, e) in enumerate(spans):
        g128.run(cprompt[s:e], ccache, need_logits=(j == len(spans) - 1))
    cref_logits = g128.logits[0].clone()
    cref_kv = [(lay.keys.clone(), lay.values.clone()) for lay in ccache.layers]
    torch.cuda.synchronize()

    def fresh():
        dc = [prefill(p)[0] for p in dprompts]
        return dc, new_cache(model)

    def round_seq(k, dc, cc, step, need):
        s, e = spans[step]
        g128.run(cprompt[s:e], cc, need_logits=need)
        rows = []
        for i in range(k):
            g1.run([dref_toks[i][step]], dc[i])
            rows.append(g1.logits[0, -1].clone())
        torch.cuda.synchronize()
        return rows

    def round_ovl(k, dc, cc, step, need, s1, s2, chunk_first, jitter, grave):
        cur = torch.cuda.current_stream()
        s1.wait_stream(cur)
        s2.wait_stream(cur)
        s, e = spans[step]
        rows = []
        evs = []

        def do_chunk():
            with torch.cuda.stream(s1):
                old = [(lay.keys, lay.values) for lay in cc.layers if getattr(lay, "is_initialized", False)]
                grave.extend(old)
                g128.run(cprompt[s:e], cc, need_logits=need)

        def do_dec():
            with torch.cuda.stream(s2):
                for i in range(k):
                    grave.extend([(lay.keys, lay.values) for lay in dc[i].layers])
                    g1.run([dref_toks[i][step]], dc[i])
                    rows.append(g1.logits[0, -1].clone())
                    ev = torch.cuda.Event(enable_timing=True)
                    ev.record(s2)
                    evs.append(ev)
        if jitter:
            time.sleep(random.random() * 0.004)
        if chunk_first:
            do_chunk()
            do_dec()
        else:
            do_dec()
            do_chunk()
        torch.cuda.synchronize()
        grave.clear()
        return rows

    # bit identity under overlap
    rng = random.Random(3)
    diffs = dict(decode_rows=0, decode_diff=0, chunk_runs=0, kv_diff=0, logits_diff=0)
    prio = torch.cuda.Stream.priority_range()
    for rep in range(12):
        k = rng.choice([1, 2, 3, 4])
        chunk_first = rng.random() < 0.5
        hp = rng.random() < 0.5
        s1 = torch.cuda.Stream()
        s2 = torch.cuda.Stream(priority=prio[1]) if hp else torch.cuda.Stream()   # [1] = highest priority
        dc, cc = fresh()
        grave = []
        for step in range(STEPS):
            rows = round_ovl(k, dc, cc, step, step == STEPS - 1, s1, s2, chunk_first, jitter=True, grave=grave)
            for i, r in enumerate(rows):
                diffs["decode_rows"] += 1
                diffs["decode_diff"] += int(not torch.equal(r, dref_logits[i][step]))
        diffs["chunk_runs"] += 1
        diffs["kv_diff"] += sum(int(not (torch.equal(lay.keys, rk) and torch.equal(lay.values, rv)))
                                for lay, (rk, rv) in zip(cc.layers, cref_kv))
        diffs["logits_diff"] += int(not torch.equal(g128.logits[0], cref_logits))
    out("identity", **diffs, priority_range=list(prio))

    # timing: one round = k decodes + one chunk (ctx grows with step)
    for k in (1, 2, 3, 4):
        res = {}
        for mode in ("seq", "ovl", "ovl_hp", "ovl_decfirst_hp"):
            ts = []
            for rep in range(3):
                dc, cc = fresh()
                s1 = torch.cuda.Stream()
                s2 = torch.cuda.Stream(priority=prio[1]) if "hp" in mode else torch.cuda.Stream()
                grave = []
                for step in range(STEPS):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    if mode == "seq":
                        round_seq(k, dc, cc, step, step == STEPS - 1)
                    else:
                        round_ovl(k, dc, cc, step, step == STEPS - 1, s1, s2, chunk_first=("decfirst" not in mode),
                                  jitter=False, grave=grave)
                    ts.append((time.perf_counter() - t) * 1e3)
            res[mode] = round(statistics.median(ts), 1)
        out("round_ms", k=k, **res)
    # solo component costs
    dc, cc = fresh()
    ts_c, ts_d = [], []
    for step in range(STEPS):
        torch.cuda.synchronize()
        t = time.perf_counter()
        s, e = spans[step]
        g128.run(cprompt[s:e], cc, need_logits=False)
        torch.cuda.synchronize()
        ts_c.append((time.perf_counter() - t) * 1e3)
        t = time.perf_counter()
        g1.run([dref_toks[0][step]], dc[0])
        torch.cuda.synchronize()
        ts_d.append((time.perf_counter() - t) * 1e3)
    out("solo_ms", chunk=round(statistics.median(ts_c), 1), decode=round(statistics.median(ts_d), 1))


if __name__ == "__main__":
    main()
