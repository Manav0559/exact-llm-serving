"""Run several shell commands in sequence (one GPU job), each with its own env, logging a header per step.

  python tools/run_many.py "TC_EXECUTOR=fast/nodecattn python -u tools/stress.py --seed 2" "python -u tools/practice.py"
"""
import subprocess
import sys
import time

for i, cmd in enumerate(sys.argv[1:]):
    print(f"=== STEP {i}: {cmd}", flush=True)
    t = time.time()
    r = subprocess.run(cmd, shell=True)
    print(f"=== STEP {i} exit {r.returncode} in {time.time() - t:.0f}s", flush=True)
