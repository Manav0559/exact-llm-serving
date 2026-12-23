"""Single-mechanism ablations for the report's controlled comparison (supplementary to the default ablation, which
replaces the whole fast executor). Each run keeps everything else of the optimized variant and switches off one
mechanism with TC_ABLATE, on both public workloads, three trials each, written under results/abl_<name>/.

  python tools/ablations.py                       # batch and prefix
  python tools/ablations.py --which batch prefix executor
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
