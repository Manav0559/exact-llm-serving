"""Draw the single-mechanism ablations: one figure and one table from the abl_*/summary.json files.

  python tools/ablation_figure.py                # reads results/abl_*/, writes results/figures/
  python tools/ablation_figure.py --runs evidence/r47_single_ablations --out evidence/r47_single_ablations/figures

CPU only; needs matplotlib. Each abl_<name>/summary.json comes from tools/ablations.py (TC_ABLATE=<name>, 3 trials
per variant). Baseline and optimized are pooled over all runs; each ablation is its own run.
Outputs: ablations.png (median with min-max over trials), ablations.csv (one row per workload and variant).
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"baseline": "#257de0", "optimized": "#f47230", "ablation": "#00b894"}
LABEL = {"batch": "no batched decode", "prefix": "no prefix reuse"}
METRIC = {"burst": ("p95_ttft_ms", "Burst: p95 time to first token (ms)"),
          "pressure": ("p95_worst_gap_ms", "Pressure: p95 worst steady-stream gap (ms)")}


def collect(runs: Path) -> dict:
    out = {w: {} for w in METRIC}
    for summ in sorted(runs.glob("abl_*/summary.json")):
        name = summ.parent.name[4:]
        s = json.loads(summ.read_text())
        for w, (key, _) in METRIC.items():
            pt = s[w]["per_trial"]
            for v in ("baseline", "optimized"):
                out[w].setdefault(v, []).extend(t[key] for t in pt[v])
            out[w][LABEL.get(name, "no " + name)] = [t[key] for t in pt["ablation"]]
            out[w].setdefault("_exact", []).extend(t["exact_fraction"] for v in pt for t in pt[v])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "results" / "figures"))
    a = ap.parse_args()
    data = collect(Path(a.runs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ablations.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["workload", "variant", "metric", "trials", "median_ms", "min_ms", "max_ms", "lowest_exact_fraction_all_variants"])
        for w, (key, _) in METRIC.items():
            for v, xs in data[w].items():
                if v != "_exact":
                    wr.writerow([w, v, key, len(xs), round(statistics.median(xs), 1), round(min(xs), 1), round(max(xs), 1), min(data[w]["_exact"])])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (w, (key, title)) in zip(axes, METRIC.items()):
        names = [v for v in data[w] if v != "_exact"]
        med = [statistics.median(data[w][v]) for v in names]
        lo = [m - min(data[w][v]) for m, v in zip(med, names)]
        hi = [max(data[w][v]) - m for m, v in zip(med, names)]
        cols = [COLOR.get(v, COLOR["ablation"]) for v in names]
        ax.bar(range(len(names)), med, color=cols, yerr=[lo, hi], capsize=3, ecolor=TEXT2, width=0.6)
        top = max(m + h for m, h in zip(med, hi))
        for i, (m, h) in enumerate(zip(med, hi)):
            ax.text(i, m + h + top * 0.015, "%.0f" % m, ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_ylim(0, top * 1.12)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(["%s\n(n=%d)" % (v, len(data[w][v])) for v in names], fontsize=8, color=TEXT)
        ax.set_title(title, fontsize=9, color=TEXT)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
    worst = min(min(data[w]["_exact"]) for w in METRIC)
    fig.suptitle("Single-mechanism ablations: median, whiskers min-max over trials; %s" % (
        "every output exact" if worst == 1.0 else "NOT all exact (lowest exact fraction %.3f)" % worst), fontsize=9, color=TEXT2)
    fig.tight_layout()
    fig.savefig(out / "ablations.png", dpi=150)
    print("wrote", out / "ablations.png", out / "ablations.csv")


if __name__ == "__main__":
    main()
