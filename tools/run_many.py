"""Run several shell commands one after another in one GPU job, with a header and exit code per step.

  python tools/run_many.py "TC_EXECUTOR=fast/nodecattn python -u tools/stress.py --seed 2" "python -u tools/practice.py"

Used for the A/B runs that must share one machine (evidence/r8_ab_end_to_end.md, evidence/r20_logits.md).
"""
import subprocess
import sys
import time

for i, cmd in enumerate(sys.argv[1:]):
    print(f"=== STEP {i}: {cmd}", flush=True)
    t = time.time()
    r = subprocess.run(cmd, shell=True)
    print(f"=== STEP {i} exit {r.returncode} in {time.time() - t:.0f}s", flush=True)
