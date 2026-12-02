# Ongoing robustness: extra stress seeds on the ship engine (Kaggle T4, tag final-2dec-b)

Each batch: 10 hidden-style traces per seed (official envelope), oracle check of every request, baseline +
optimized replays, judge-style score and guards.

| seed | burst mean | pressure mean | exact | guards | selftest |
|---|---|---|---|---|---|
| 10 | 18.80 | 18.10 | 10/10 traces | all pass | ok |
| 11 | 18.09 | 18.61 | 10/10 traces | all pass | ok |

Running total on the final engine (seeds 3-11 plus edge cases): every request exact.
