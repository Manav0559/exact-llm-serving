"""How much of a replay is host time between forwards? (from the traces of an unprofiled practice run)

The engine records (t_ms, action, request_id) after every forward ("D" decode, "P" prefill chunk), once the
result has reached the host. The interval between two entries is the forward's GPU time plus the host work in
between (scheduler, emit, Python, driver loop, waiting for arrivals). For each forward type this prints the
median and p90 interval and the excess over the ~5th percentile, summed per replay.

  python tools/host_gaps.py [--results results] [--variant optimized]        # CPU only; reads traces.json

Use it on runs without batched decode (TC_BATCH=0), such as the one in evidence/r8_ab_end_to_end.md (4-5% host
time). A batched round writes one "D" entry per request at the same moment, so on batched runs, including results/,
the "D" excess is not host time.
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--variant", default="optimized")
    a = ap.parse_args()
    traces = json.loads((a.results / "traces.json").read_text())
    for w, vs in traces.items():
        runs = vs.get(a.variant, [])
        for ti, run in enumerate(runs):
            tr = run["trace"]
            by = defaultdict(list)
            for (t0, a0, _), (t1, a1, _) in zip(tr, tr[1:]):
                by[a1].append(t1 - t0)          # interval ending with a forward of type a1
            span = tr[-1][0] - tr[0][0] if tr else 0
            excess = 0.0
            parts = []
            for k, xs in sorted(by.items()):
                xs = sorted(xs)
                floor = xs[max(0, len(xs) // 20)]          # ~5th percentile: forward + minimal host work
                ex = sum(x - floor for x in xs)
                excess += ex
                parts.append(f"{k}: n={len(xs)} p5={floor:.1f} med={statistics.median(xs):.1f} "
                             f"p90={xs[int(0.9 * (len(xs) - 1))]:.1f} excess={ex:.0f}ms")
            print(f"{w} trial {ti}: span {span:.0f} ms, excess over p5 {excess:.0f} ms "
                  f"({100 * excess / max(span, 1):.1f}%) | " + " | ".join(parts))


if __name__ == "__main__":
    main()
