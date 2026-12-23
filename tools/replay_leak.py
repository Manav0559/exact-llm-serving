"""Many replays in one process, as the judge does (a fresh engine per factory call): every replay exact,
and no state, memory or engine object survives between replays.

  python tools/replay_leak.py [--replays 30]          # CPU tiny model, or the real model on CUDA with --cuda
Prints one RL line per replay (exact, live engines, tensors alive, CUDA allocated MiB) and a summary.
"""
import argparse, gc, json, random, sys, weakref
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import torch  # noqa: E402
from twoclocks import driver  # noqa: E402
from twoclocks.model import oracle_tokens  # noqa: E402


def live_tensors():
    n = 0
    for o in gc.get_objects():
        try:
            if torch.is_tensor(o):
                n += 1
        except Exception:
            pass
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", type=int, default=30)
    ap.add_argument("--cuda", action="store_true")
    a = ap.parse_args()
    from types import SimpleNamespace
    if a.cuda:
        from twoclocks.model import load_target
        model, dev, vocab = load_target(), "cuda", 151000
    else:
        from test_engine import tiny_model
        torch.set_num_threads(1)
        model, dev, vocab = tiny_model(5), "cpu", 512
    ctx = SimpleNamespace(target=model, device=dev, eos_id=0, max_active=8)
    import submission
    rng = random.Random(7)
    base = [rng.randrange(1, vocab) for _ in range(800)]
    refs, alloc0, tens0 = [], None, None
    worst = 0
    for i in range(a.replays):
        reqs = []
        for k in range(rng.randint(4, 12)):
            L = rng.choice([1, 40, 129, 300, 768])
            p = base[:L] if rng.random() < .5 else [rng.randrange(1, vocab) for _ in range(L)]
            reqs.append(dict(request_id="q%d" % k, arrival_ms=rng.choice([0, 0, 5, 20]), prompt_ids=p, output_tokens=rng.randint(1, 64 if a.cuda else 16)))
        oracle = {r["request_id"]: oracle_tokens(model, r["prompt_ids"], r["output_tokens"], device=dev) for r in reqs}
        eng = submission.make_engine(ctx, "optimized" if i % 4 else "ablation")
        rec = driver.run_replay(eng, reqs, pressure=False, time_limit_s=600)
        exact = all(rec["token_ids"][k] == oracle[k] for k in oracle)
        refs.append(weakref.ref(eng))
        del eng, rec
        gc.collect()
        if a.cuda:
            torch.cuda.synchronize()
        alive = sum(1 for r in refs if r() is not None)
        mib = torch.cuda.memory_allocated() / 2 ** 20 if a.cuda else 0.0
        tens = live_tensors()
        if i == 1:
            alloc0, tens0 = mib, tens
        if i >= 1:
            worst = max(worst, mib - alloc0)
        print("RL", json.dumps(dict(replay=i, exact=exact, engines_alive=alive, tensors=tens, cuda_alloc_mib=round(mib, 1))), flush=True)
        if not exact:
            sys.exit(1)
    print("RL_SUMMARY", json.dumps(dict(replays=a.replays, engines_alive=alive, tensor_growth=tens - tens0,
                                         cuda_alloc_growth_mib=round(worst, 1))), flush=True)


if __name__ == "__main__":
    main()
