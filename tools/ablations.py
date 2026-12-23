"""How much does each single mechanism contribute?

Runs tools/practice.py once per mechanism with TC_ABLATE set: the ablation variant keeps everything else of the
optimized engine and switches off only that mechanism. Both public workloads, three trials per variant, written
to results/abl_<name>/. (The default ablation in results/ replaces the whole fast executor.)

  python tools/ablations.py                      # needs a T4; batch and prefix
  python tools/ablations.py --which batch prefix executor

Results: results/abl_batch/, results/abl_prefix/ (Colab T4); evidence/r47_single_ablations.md (earlier Kaggle run).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", nargs="+", default=["batch", "prefix"], choices=["batch", "prefix", "executor", "scheduler"])
    ap.add_argument("--trials", type=int, default=3)
    a = ap.parse_args()
    for name in a.which:
        env = dict(os.environ, TC_ABLATE=name)
        cmd = [sys.executable, str(ROOT / "tools" / "practice.py"), "--tag", "abl_" + name, "--trials", str(a.trials),
               "--variants", "baseline", "optimized", "ablation"]
        print("+", "TC_ABLATE=" + name, " ".join(cmd), flush=True)
        r = subprocess.run(cmd, env=env, cwd=ROOT)
        if r.returncode != 0:
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
