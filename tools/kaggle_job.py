"""Run a repository script as a private Kaggle T4 job and fetch its output (development runs only).

  python tools/kaggle_job.py push   --slug tc-smoke --entry probes/smoke.py [--args "..."]
  python tools/kaggle_job.py status --slug tc-smoke
  python tools/kaggle_job.py fetch  --slug tc-smoke --out runs/tc-smoke

Runs on any machine with the kaggle command line tool logged in; set KAGGLE_USER to your account.
The Kaggle runs named in evidence/ were made this way. The official results come from a Colab T4 (README.md).
"""
import argparse
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
USER = os.environ.get("KAGGLE_USER") or sys.exit("set KAGGLE_USER to your Kaggle account name")
DEFAULT_PATHS = ["twoclocks", "probes", "kit", "submission.py", "tools/practice.py"]
BUILD = Path(os.environ.get("TC_BUILD_DIR", "/tmp/tc-kaggle"))

RUNNER = r'''
import base64, io, os, subprocess, sys, tarfile, time
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
SRC = "/kaggle/working/src"
os.makedirs(SRC, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz").extractall(SRC)
def sh(cmd):
    print("+", cmd, flush=True)
    return subprocess.run(cmd, shell=True)
sh("nvidia-smi")
t0 = time.time()
if SETUP:
    sh(f"{sys.executable} -m pip uninstall -y -q torchaudio")
    r = sh(f"{sys.executable} -m pip install -q -r {SRC}/kit/benchmark/requirements-t4.txt")
    if r.returncode:
        sys.exit("pip install failed")
print(f"setup {time.time()-t0:.0f}s", flush=True)
os.chdir(SRC)
r = sh(f"{sys.executable} -u {ENTRY} {ARGS}")
sys.exit(r.returncode)
'''


def bundle(paths):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in paths:
            full = REPO / p
            if full.exists():
                tar.add(full, arcname=p, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    return base64.b64encode(buf.getvalue()).decode()


def push(a):
    d = BUILD / a.slug
    d.mkdir(parents=True, exist_ok=True)
    script = (f"BUNDLE = {bundle(DEFAULT_PATHS + a.extra)!r}\nSETUP = {not a.no_setup}\n"
              f"ENTRY = {a.entry!r}\nARGS = {a.args!r}\n" + RUNNER)
    (d / "run.py").write_text(script)
    meta = {
        "id": f"{USER}/{a.slug}", "title": a.slug, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "enable_tpu": False, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    subprocess.run(["kaggle", "kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4"], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "status", "fetch"])
    ap.add_argument("--slug", required=True)
    ap.add_argument("--entry", default="probes/smoke.py")
    ap.add_argument("--args", default="")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--no-setup", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "push":
        push(a)
    elif a.cmd == "status":
        subprocess.run(["kaggle", "kernels", "status", f"{USER}/{a.slug}"])
    else:
        out = a.out or str(REPO / "runs" / a.slug)
        Path(out).mkdir(parents=True, exist_ok=True)
        subprocess.run(["kaggle", "kernels", "output", f"{USER}/{a.slug}", "-p", out, "-o"])


if __name__ == "__main__":
    sys.exit(main())
