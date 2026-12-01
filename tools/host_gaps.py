"""Host overhead between forwards, from an unprofiled practice run's engine traces.

The engine appends (t_ms, action, rid) after every forward ("D" decode, "P" prefill chunk), where t is
taken after the forward's result is host-ready. So consecutive entries differ by: forward GPU time +
host work in between (scheduler, emit, Python, driver step loop, waiting for arrivals).
This tool reports, per transition type, the median and p90 interval, and the excess over the fastest
intervals of the same type (a lower bound on the forward's own time), summed per replay.

  python tools/host_gaps.py [--results results]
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
