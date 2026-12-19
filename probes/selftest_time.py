"""Time the warmup self-test on the real model and report its result per tier (fresh process).

  python probes/selftest_time.py
Prints ST lines: executor spec, result, seconds; then one engine build (make_engine) as the judge's warmup does.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from twoclocks.model import load_target  # noqa: E402
from twoclocks.engine import build_executor  # noqa: E402
from twoclocks.selftest import fast_selftest  # noqa: E402

model = load_target()
for spec in ("fast/batch", "fast/nobatch"):
    torch.cuda.synchronize(); t = time.time()
    res = fast_selftest(model, "cuda", lambda: build_executor(model, "cuda", spec))
    torch.cuda.synchronize()
    print("ST", json.dumps({"spec": spec, "result": res, "s": round(time.time() - t, 2)}), flush=True)
from types import SimpleNamespace  # noqa: E402
import submission  # noqa: E402
ctx = SimpleNamespace(target=model, device="cuda", eos_id=151643, max_active=8)
t = time.time(); eng = submission.make_engine(ctx, "optimized"); torch.cuda.synchronize()
print("ST", json.dumps({"make_engine_first_s": round(time.time() - t, 2), "selftest": eng.counters.get("fast_selftest"),
                         "executor": eng.counters.get("executor")}), flush=True)
