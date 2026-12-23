"""Draw the figures and tables of a practice run from its raw results.

  python tools/figures.py                                  # reads results/, writes results/figures/
  python tools/figures.py --results DIR --out DIR

CPU only; needs matplotlib. Inputs: practice.json (raw per-trial records), summary.json (per-trial metrics +
counters + judge-style scores). Steady streams come from the published manifest (kit/public-workloads.json) or
--inputs. Outputs:
  metrics.md / metrics.csv     median metrics per workload and variant, judge-style ratio, points, guards
  counters.md                  engine counters per workload and variant (first trial)
  per_request.csv              per request and variant: median TTFT, worst gap, token count
  burst_ttft.png               Burst: TTFT per request (median over trials), one dot per variant
  pressure_gaps.png            Pressure: steady-stream inter-token gaps over time, one panel per variant
                               (median trial by p95 worst gap); trigger and other releases marked
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twoclocks import driver  # noqa: E402

# Fixed categorical order (validated default palette, light surface): identity follows the variant.
COLOR = {"baseline": "#257de0", "optimized": "#f47230", "ablation": "#00b894"}
MARKER = {"baseline": "o", "optimized": "s", "ablation": "^"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def steady_ids(inputs: Path | None) -> dict:
    if inputs and inputs.exists():
        d = json.loads(inputs.read_text())
    else:
        d = json.loads((ROOT / "kit" / "public-workloads.json").read_text())
    return {w: {r["request_id"] for r in d.get(w, []) if r.get("steady")} for w in ("burst", "pressure")}


def med(xs):
    return statistics.median(xs) if xs else None


def r1(x):
    return None if x is None else round(x, 1)


def tables(summary, raw, out: Path):
    rows = []
    for w, s in summary.items():
        pt = s["per_trial"]
        for v, ms in pt.items():
            row = dict(workload=w, variant=v, trials=len(ms),
                       p95_ttft_ms=r1(med([m["p95_ttft_ms"] for m in ms])),
                       p95_worst_gap_ms=r1(med([m["p95_worst_gap_ms"] for m in ms if "p95_worst_gap_ms" in m])),
                       makespan_ms=r1(med([m["makespan_ms"] for m in ms])),
                       min_exact_fraction=min(m.get("exact_fraction", float("nan")) for m in ms),
                       peak_mib=r1(med([m["peak_allocated_mib"] for m in ms if "peak_allocated_mib" in m])))
            js = s.get(f"judge_style_{v}")
            if js:
                row.update(ratio=round(js["ratio"], 3), points=round(js["score"], 2),
                           guard_makespan=js["guard_makespan"], guard_ttft=js["guard_ttft"])
            rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + " |" for r in rows]
    (out / "metrics.md").write_text("\n".join(md) + "\n")

    ckeys = ("executor", "fast_selftest", "final_logits", "forwards_prefill", "forwards_decode",
             "prefix_chunks_reused", "full_prompt_hits", "follower_tokens", "calib_decode_ms", "calib_chunk_ms")
    md = ["| workload | variant | " + " | ".join(ckeys) + " |", "|---|---|" + "---|" * len(ckeys)]
    for w, s in summary.items():
        for v, ms in s["per_trial"].items():
            c = ms[0].get("counters", {})
            md.append(f"| {w} | {v} | " + " | ".join(str(c.get(k, "")) for k in ckeys) + " |")
    (out / "counters.md").write_text("\n".join(md) + "\n")

    with open(out / "per_request.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["workload", "variant", "request_id", "median_ttft_ms", "median_worst_gap_ms", "tokens"])
        for w, vs in raw["workloads"].items():
            for v, d in vs.items():
                for k in d["trials"][0]["commit_ms"]:
                    tt, gg = [], []
                    for t in d["trials"]:
                        c, s0 = t["commit_ms"][k], t["scheduled_arrival_ms"][k]
                        tt.append(c[0] - s0)
                        if len(c) > 1:
                            gg.append(max(b - a for a, b in zip(c, c[1:])))
                    wr.writerow([w, v, k, r1(med(tt)), r1(med(gg)), len(d["trials"][0]["token_ids"][k])])


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)


def burst_ttft(raw, out: Path):
    import matplotlib.pyplot as plt
    vs = raw["workloads"]["burst"]
    first = next(iter(vs.values()))["trials"][0]
    ids = sorted(first["commit_ms"], key=lambda k: (first["scheduled_arrival_ms"][k], k))
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(ids) + 1.6), dpi=160)
    for v, d in vs.items():
        xs = [med([t["commit_ms"][k][0] - t["scheduled_arrival_ms"][k] for t in d["trials"]]) for k in ids]
        p95s = [driver.p95([t["commit_ms"][k][0] - t["scheduled_arrival_ms"][k] for k in ids]) for t in d["trials"]]
        ax.scatter(xs, range(len(ids)), s=36, marker=MARKER.get(v, "o"), color=COLOR.get(v, TEXT2),
                   edgecolors="white", linewidths=1.0, zorder=3, label=f"{v} (p95 {med(p95s):.0f} ms)")
    ax.set_yticks(range(len(ids)))
    ax.set_yticklabels([f"{k} @{first['scheduled_arrival_ms'][k]:.0f}" for k in ids])
    ax.invert_yaxis()
    ax.set_xlabel("time to first token (ms), median of trials", color=TEXT)
    ax.set_title("Burst: TTFT per request (request @ scheduled arrival, ms)", color=TEXT, loc="left", fontsize=10)
    ax.set_xlim(left=0)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "burst_ttft.png")
    plt.close(fig)


def pressure_gaps(raw, summary, steady: set, out: Path):
    import matplotlib.pyplot as plt
    vs = raw["workloads"]["pressure"]
    pt = summary["pressure"]["per_trial"]
    fig, axes = plt.subplots(len(vs), 1, figsize=(7.5, 2.1 * len(vs) + 0.6), dpi=160, sharex=True, sharey=True)
    axes = axes if len(vs) > 1 else [axes]
    for ax, (v, d) in zip(axes, vs.items()):
        gaps = [m.get("p95_worst_gap_ms", 0) for m in pt[v]]
        i = sorted(range(len(gaps)), key=gaps.__getitem__)[len(gaps) // 2]       # median trial
        t = d["trials"][i]
        col = COLOR.get(v, TEXT2)
        for k in sorted(steady):
            c = t["commit_ms"][k]
            ax.plot(c[1:], [b - a for a, b in zip(c, c[1:])], color=col, linewidth=1.2, alpha=0.85)
        others = [k for k in t["commit_ms"] if k not in steady]
        trig = min(t["scheduled_arrival_ms"][k] for k in others) if others else None
        for k in others:
            ax.axvline(t["scheduled_arrival_ms"][k], color=TEXT2, linewidth=0.6, linestyle=":")
        if trig is not None:
            ax.axvline(trig, color=TEXT, linewidth=0.9, linestyle="--")
        ax.set_title(f"{v}: p95 worst steady gap {gaps[i]:.0f} ms (median trial, #{i})", color=TEXT, loc="left",
                     fontsize=8.5)
        ax.set_ylabel("gap (ms)", color=TEXT)
        ax.set_ylim(bottom=0)
        style(ax)
    axes[-1].set_xlabel("commit time since replay start (ms); dotted = other requests' releases", color=TEXT)
    fig.suptitle("Pressure: inter-token gaps of the 4 steady streams (dashed = first triggered release)",
                 color=TEXT, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "pressure_gaps.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--inputs", type=Path, default=None, help="tokenized inputs with steady flags (optional)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    raw = json.loads((a.results / "practice.json").read_text())
    summary = json.loads((a.results / "summary.json").read_text())
    tables(summary, raw, out)
    import matplotlib
    matplotlib.use("Agg")
    if "burst" in raw["workloads"]:
        burst_ttft(raw, out)
    if "pressure" in raw["workloads"]:
        pressure_gaps(raw, summary, steady_ids(a.inputs)["pressure"], out)
    for p in sorted(out.iterdir()):
        print(p)


if __name__ == "__main__":
    main()
