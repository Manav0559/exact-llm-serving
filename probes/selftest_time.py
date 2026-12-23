"""How long does the warmup self-test take on the real model, with and without batched decode?

Times the self-test for two executor specs in a fresh process, then one engine build (make_engine) as the judge's
warmup does.

  python probes/selftest_time.py                 # needs a T4; prints ST lines (JSON)

Result: evidence/r41_selftest_coverage.md
"""
import json
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

import submission  # noqa: E402
from twoclocks.engine import build_executor  # noqa: E402
from twoclocks.model import load_target  # noqa: E402
from twoclocks.selftest import fast_selftest  # noqa: E402

model = load_target()
for spec in ("fast/batch", "fast/nobatch"):
    torch.cuda.synchronize()
    t = time.time()
    res = fast_selftest(model, "cuda", lambda: build_executor(model, "cuda", spec))
    torch.cuda.synchronize()
    print("ST", json.dumps({"spec": spec, "result": res, "s": round(time.time() - t, 2)}), flush=True)

ctx = SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8)
t = time.time()
eng = submission.make_engine(ctx, "optimized")
torch.cuda.synchronize()
print("ST", json.dumps({"make_engine_first_s": round(time.time() - t, 2), "selftest": eng.counters.get("fast_selftest"),
                         "executor": eng.counters.get("executor")}), flush=True)
