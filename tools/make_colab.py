"""Build a self-contained Colab notebook (repository HEAD embedded as base64) for one T4 round.

  python tools/make_colab.py OUT.ipynb --official                    # practice run, then download results.zip
  python tools/make_colab.py OUT.ipynb --exp "dl150:TC_POLICY=deadline TC_GAP_MS=150"
  python tools/make_colab.py OUT.ipynb --no-main --no-probe --run "python probes/batch_edges.py"

The default notebook checks the GPU, unpacks the code, installs the pinned stack, runs probes/lean_check.py and
the practice experiment (baseline/optimized/ablation), then each --exp (optimized only, with its environment
variables), and prints TCRESULT lines scored against the main baseline.

Runs on any machine with git; only committed code is embedded. The intermediate src.zip is written to TC_COLAB_DIR
(default: ../06_colab next to the repository, which must exist).
"""
import argparse
import base64
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SUMMARY = r'''
import json, sys, glob, os
sys.path.insert(0, '/content/src')
from twoclocks.driver import score_family
main = json.load(open('/content/src/results/main/summary.json'))
def short(m):
    return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in m.items() if k != 'counters'}
for w in main:
    base = main[w]['per_trial']['baseline']
    print('TCRESULT', w, 'baseline', json.dumps([short(m) for m in base]))
    for d in sorted(glob.glob('/content/src/results/*/summary.json')):
        tag = d.split('/')[-2]
        s = json.load(open(d))
        for v, ms in s[w]['per_trial'].items():
            if v == 'baseline':
                continue
            sc = score_family(base, ms, w == 'pressure')
            c = ms[0].get('counters', {})
            print('TCRESULT', w, f'{tag}/{v}', json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in sc.items()}),
                  'trials', json.dumps([short(m) for m in ms]), 'counters0', json.dumps({k: (round(x, 1) if isinstance(x, float) else x) for k, x in c.items()}))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--exp", action="append", default=[], help="tag:ENV=V ENV2=V2 (optimized only)")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--no-main", action="store_true", help="skip the main practice run")
    ap.add_argument("--stress", type=int, default=0, help="run tools/stress.py with this many traces")
    ap.add_argument("--run", action="append", default=[], help="extra command run from the repo root (own cell)")
    ap.add_argument("--official", action="store_true",
                    help="official practice run: python tools/practice.py -> results/, then download a zip")
    a = ap.parse_args()
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    zip_path = Path(os.environ.get("TC_COLAB_DIR", ROOT.parent / "06_colab")) / "src.zip"
    subprocess.run(["git", "archive", "--format=zip", "-o", str(zip_path), "HEAD"], check=True, cwd=ROOT)
    b64 = base64.b64encode(zip_path.read_bytes()).decode()
    cells = [
        ("markdown", f"# exact-llm-serving: T4 round (code {sha})\nRuntime → **T4 GPU**, then **Run all**. Results print as `TCRESULT` lines in the last cell."),
        ("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        ("code", f"import base64, io, zipfile, shutil, os\nshutil.rmtree('/content/src', ignore_errors=True)\nzipfile.ZipFile(io.BytesIO(base64.b64decode('{b64}'))).extractall('/content/src')\nprint('extracted code {sha}')"),
        ("code", "%cd /content/src\n!python -c \"import torch,transformers;assert torch.__version__=='2.12.0+cu126' and transformers.__version__=='5.15.1'\" 2>/dev/null || python kit/benchmark/setup_t4.py 2>&1 | tail -2"),
    ]
    if a.official:
        cells.append(("code", "!cd /content/src && python -u tools/practice.py 2>&1 | grep -vE 'Warning|warn' | tail -12 | cut -c1-300"))
        cells.append(("code", "!cd /content/src && zip -qr /content/results.zip results && ls -la results\nfrom google.colab import files\nfiles.download('/content/results.zip')"))
        a.no_probe, a.no_main = True, True
    if not a.no_probe:
        cells.append(("code", "!mkdir -p /content/out && cd /content/src && TC_OUT=/content/out python -u probes/lean_check.py > /content/out/lean.log 2>&1; grep -E '^\\[|Error|error' /content/out/lean.log | cut -c1-1500"))
    if a.stress:
        cells.append(("code", f"!cd /content/src && python -u tools/stress.py --traces {a.stress} --seed 1 > /content/out_stress.log 2>&1; grep -E 'TCST|Error|error' /content/out_stress.log | cut -c1-600"))
    if not a.no_main:
        cells.append(("code", f"!cd /content/src && python -u tools/practice.py --trials {a.trials} --tag main > /content/out_main.log 2>&1; grep -E '^(burst|pressure) ' /content/out_main.log | sed 's/\"counters\".*//' | cut -c1-300; tail -3 /content/out_main.log | cut -c1-300"))
    for i, cmd in enumerate(a.run):
        cells.append(("code", f"!cd /content/src && {cmd} > /content/out_run{i}.log 2>&1; "
                              f"grep -vE 'Warning|warn|^\\s*$' /content/out_run{i}.log | tail -60 | cut -c1-400"))
    for e in a.exp:
        tag, env = e.split(":", 1)
        cells.append(("code", f"!cd /content/src && {env} python -u tools/practice.py --trials {a.trials} --tag {tag} --variants optimized > /content/out_{tag}.log 2>&1; tail -2 /content/out_{tag}.log | cut -c1-300"))
    if not a.no_main:
        cells.append(("code", SUMMARY))
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "cells": []}
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    Path(a.out).write_text(json.dumps(nb))
    print(a.out, Path(a.out).stat().st_size, "bytes; code", sha, "; cells", len(cells))


if __name__ == "__main__":
    main()
