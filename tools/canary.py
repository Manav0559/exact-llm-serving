"""Do the oracle, the baseline and both submission variants give the organisers' four canary tokens?

  python tools/canary.py     # needs a T4; run after kit/benchmark/setup_t4.py

Each engine gets the request alone, then 8 copies at once (batched decode). Result: evidence/r51_official_canary.md
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission  # noqa: E402
from twoclocks import driver  # noqa: E402
from twoclocks.model import TARGET, TARGET_REVISION, load_target, oracle_tokens  # noqa: E402
from twoclocks.variants import make_variant  # noqa: E402


def main():
    canary = json.loads((ROOT / "evidence" / "r51_official_canary" / "public-oracle.json").read_text())
    req, want = canary["request"], canary["expected_token_ids"]
    pins = (TARGET, TARGET_REVISION, torch.__version__, transformers.__version__)
    print("pins match", pins == tuple(canary[k] for k in ("target", "revision", "torch", "transformers")), torch.cuda.get_device_name(0))
    model = load_target("cuda")
    eos = model.generation_config.eos_token_id
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=int(eos[0] if isinstance(eos, list) else eos), max_active=8)
    got = {"oracle": [oracle_tokens(model, req["prompt_ids"], req["output_tokens"])]}
    factories = {"baseline": lambda: make_variant(ctx, "baseline"),
                 "optimized": lambda: submission.make_engine(ctx, "optimized"),
                 "ablation": lambda: submission.make_engine(ctx, "ablation")}
    for name, make in factories.items():
        driver.warmup(make)
        got[name] = list(driver.run_replay(make(), [dict(req)], pressure=False)["token_ids"].values())
        copies = [dict(req, request_id=f"c{i}") for i in range(8)]
        got[name + " x8"] = list(driver.run_replay(make(), copies, pressure=False)["token_ids"].values())
    for name, outputs in got.items():
        print("CANARY", name, outputs[0], "MATCH" if all(o == want for o in outputs) else "DIFFERENT")
    return 0 if all(o == want for outputs in got.values() for o in outputs) else 1


if __name__ == "__main__":
    sys.exit(main())
