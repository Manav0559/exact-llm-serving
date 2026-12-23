"""Check a results folder: complete files, pinned environment, exact outputs, scores recomputed from the trials.

  python tools/check_results.py [results_dir]    # CPU only, no packages needed; default: results/

Checks, each printed as PASS / WARN / FAIL:
  1. files: practice.json, summary.json and traces.json exist and parse;
  2. environment: a T4 GPU and the pinned torch / transformers versions;
  3. per family (burst, pressure): every optimized and ablation trial is exact (exact_fraction 1.0); the score is
     recomputed from the per-trial numbers with the judge-style rule (median p95 latency ratio, makespan guard and
     TTFT guard at 1.25x, score = 20 * min(1, ratio / 2)) and must match summary.json;
  4. the optimized ratio is compared with the earlier T4 practice runs of the batched engine in evidence/ (r36, r37,
     r42, r45, r47: burst 3.1-3.7x, pressure 2.7-3.8x); a ratio outside 2.4-4.5x is a WARN to look at, not a failure;
  5. if CHECK_FORBIDDEN is set (comma-separated words), no file mentions any of them.
Exit code 1 if any check FAILs; a WARN is something to look at, not a broken run.
"""
import json
import os
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
TORCH, TRANSFORMERS = "2.12.0+cu126", "5.15.1"
EXPECTED = {"burst": (3.1, 3.7), "pressure": (2.7, 3.8)}     # optimized ratio on earlier T4 runs (evidence/)
PLAUSIBLE = (2.4, 4.5)
FORBIDDEN = tuple(w.strip().lower() for w in os.environ.get("CHECK_FORBIDDEN", "").split(",") if w.strip())

fails = 0


def say(level, msg):
    global fails
    fails += level == "FAIL"
    print("%-4s %s" % (level, msg))


def score_family(base, opt, pressure):
    key = "p95_worst_gap_ms" if pressure else "p95_ttft_ms"
    B, T = median(m[key] for m in base), median(m[key] for m in opt)
    exact = all(m.get("exact_fraction", 1.0) == 1.0 for m in opt)
    g_mk = median(m["makespan_ms"] for m in opt) <= 1.25 * median(m["makespan_ms"] for m in base)
    g_tt = (not pressure) or median(m["p95_ttft_ms"] for m in opt) <= 1.25 * median(m["p95_ttft_ms"] for m in base)
    ok = exact and g_mk and g_tt
    return dict(ratio=B / max(T, 1e-3), exact=exact, guard_makespan=g_mk, guard_ttft=g_tt,
                score=20 * min(1.0, B / (2 * max(0.001, T))) if ok else 0.0)


def main(argv):
    d = Path(argv[1]) if len(argv) > 1 else ROOT / "results"
    data = {}
    for name in ("practice.json", "summary.json", "traces.json"):
        p = d / name
        if not p.exists():
            say("FAIL", "%s is missing" % p)
            continue
        try:
            data[name] = json.loads(p.read_text())
            say("PASS", "%s parses (%d bytes)" % (name, p.stat().st_size))
        except ValueError as e:
            say("FAIL", "%s does not parse: %s" % (name, e))
    env = (data.get("practice.json") or {}).get("environment", {})
    if env:
        say("PASS" if "T4" in str(env.get("gpu")) else "FAIL", "GPU: %s" % env.get("gpu"))
        say("PASS" if env.get("torch") == TORCH else "FAIL", "torch %s (pinned %s)" % (env.get("torch"), TORCH))
        say("PASS" if env.get("transformers") == TRANSFORMERS else "FAIL",
            "transformers %s (pinned %s)" % (env.get("transformers"), TRANSFORMERS))
    summary = data.get("summary.json") or {}
    for fam in ("burst", "pressure"):
        if fam not in summary:
            say("FAIL", "%s: missing from summary.json" % fam)
            continue
        pt = summary[fam].get("per_trial", {})
        if "baseline" not in pt or "optimized" not in pt:
            say("FAIL", "%s: baseline or optimized trials missing" % fam)
            continue
        for v, trials in sorted(pt.items()):
            if v == "baseline":
                continue
            bad = [i for i, m in enumerate(trials) if m.get("exact_fraction", 1.0) != 1.0]
            say("FAIL" if bad else "PASS", "%s %s: %d trials, %s" % (
                fam, v, len(trials), "not exact in trials %s" % bad if bad else "all exact"))
        for v in sorted(k for k in pt if k != "baseline"):
            mine = score_family(pt["baseline"], pt[v], fam == "pressure")
            stored = summary[fam].get("judge_style_%s" % v, {})
            same = stored and abs(stored.get("score", -1) - mine["score"]) < 1e-6 and abs(stored.get("ratio", -1) - mine["ratio"]) < 1e-6
            say("PASS" if same else "FAIL", "%s %s: ratio %.2fx, guards %s/%s, score %.2f (recomputed%s)" % (
                fam, v, mine["ratio"], "pass" if mine["guard_makespan"] else "FAIL", "pass" if mine["guard_ttft"] else "FAIL",
                mine["score"], ", matches summary.json" if same else ", DIFFERS from summary.json %s" % stored.get("score")))
            if v == "optimized":
                if mine["score"] < 20.0:
                    say("WARN", "%s optimized: score %.2f is below the cap of 20 (a valid run; compare with evidence/)" % (fam, mine["score"]))
                lo, hi = EXPECTED[fam]
                if PLAUSIBLE[0] <= mine["ratio"] <= PLAUSIBLE[1]:
                    say("PASS", "%s optimized ratio %.2fx is in the range of earlier T4 runs (%.1f-%.1fx, plausible %.1f-%.1fx)" % (
                        fam, mine["ratio"], lo, hi, PLAUSIBLE[0], PLAUSIBLE[1]))
                else:
                    say("WARN", "%s optimized ratio %.2fx is outside %.1f-%.1fx: compare with evidence/ before committing" % (
                        fam, mine["ratio"], PLAUSIBLE[0], PLAUSIBLE[1]))
    if FORBIDDEN:
        hits = [p.name for p in d.rglob("*") if p.is_file() and any(w in p.read_text(errors="ignore").lower() for w in FORBIDDEN)]
        say("FAIL" if hits else "PASS", "words from CHECK_FORBIDDEN: %s" % (", ".join(hits) if hits else "none found"))
    print("result: %s" % ("FAIL (%d)" % fails if fails else "all checks pass"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
