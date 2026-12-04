"""Tune the live signal score on SIMULATED answers (demo tuning, not validation).

Generates word-level timelines for simulated candidates: "natural" (spontaneous) answers
and "ai_like" answers (read aloud: faster, few pauses, no fillers), plus a hard-negative
"fluent_natural" class (a naturally smooth speaker). Each timeline goes through the real
pipeline (answers_view -> session_signal), emulating a live call where the score is read
after every answer. A random search picks signal weights and full-scale values; results
are reported on seeds the search never saw.

The AI-like behaviour is OUR ASSUMPTION about reading aloud, so this shows the score behaves
sensibly on the staged demo condition. It says nothing about real interviews.

    .venv/bin/python experiments/signal_score/simulate_and_tune.py [--trials 3000]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics

from interview_integrity.live.answer_features import answers_view
from interview_integrity.live import answer_features
from interview_integrity.live.signal_score import SIGNALS, session_signal

N_ANSWERS = 9          # per simulated call
MIN_BASELINE = 3       # other complete answers needed before scoring


def poisson(rng: random.Random, lam: float) -> int:
    l, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= l:
            return k
        k += 1


def person(rng: random.Random) -> dict:
    return {
        "wpm": rng.gauss(150, 15),               # speech pace, words per minute
        "pause_rate": rng.uniform(3.0, 9.0),     # long pauses per 100 words (as measured)
        "filler_rate": rng.uniform(0.5, 3.5),    # fillers per 100 words that survive ASR
    }


def gen_answer(rng, who, kind, t0):
    n = rng.randint(35, 70)
    if kind == "natural":
        speed, pauses, fillers = rng.gauss(1.0, 0.08), rng.lognormvariate(0, 0.35), 1.0
    elif kind == "fluent_natural":      # hard negative: smooth but genuinely spontaneous
        speed, pauses, fillers = rng.gauss(1.10, 0.08), rng.lognormvariate(math.log(0.6), 0.35), 0.6
    else:                               # ai_like: read aloud
        speed, pauses, fillers = rng.gauss(1.25, 0.08), rng.lognormvariate(math.log(0.15), 0.5), 0.1
    wpm = max(80.0, who["wpm"] * speed)
    per_word = 60.0 / wpm
    n_pause = poisson(rng, who["pause_rate"] * pauses * n / 100.0)
    n_fill = poisson(rng, who["filler_rate"] * fillers * n / 100.0)
    pause_at = set(rng.sample(range(1, n), min(n_pause, n - 1)))
    fill_at = set(rng.sample(range(n), min(n_fill, n)))
    words, t = [], t0
    for i in range(n):
        if i in pause_at:
            t += rng.uniform(0.85, 1.6)                      # measured long pause
        d = per_word * 0.8 * rng.uniform(0.8, 1.2)
        words.append({"text": "um" if i in fill_at else f"w{i}", "start": round(t, 3), "end": round(t + d, 3)})
        t += d + per_word * 0.2 * rng.uniform(0.5, 1.5)
    return words, t


_CACHE: dict = {}


def build_cases(seeds, min_baseline, mix):
    """Measure each simulated call once; scoring is what the search varies."""
    key = (tuple(seeds), min_baseline, mix)
    if key in _CACHE:
        return _CACHE[key]
    answer_features.MIN_BASELINE_ANSWERS = min_baseline
    cases = []
    for seed in seeds:
        rng = random.Random(seed)
        later = [rng.choice(mix) for _ in range(N_ANSWERS - 4)]
        who = person(rng)
        kinds = ["natural"] * 4 + later
        words, t = [], 0.0
        for idx, kind in enumerate(kinds):
            w, t = gen_answer(rng, who, kind, t + rng.uniform(8, 15))
            words += w
            if idx < min_baseline:
                continue
            view = answers_view([{"is_final": True, "words": words}], now_seconds=t + 5.0, session_open=True)
            cases.append((kind, view))
    _CACHE[key] = cases
    return cases


def evaluate(signals, seeds, min_baseline=MIN_BASELINE, mix=("natural", "ai_like", "fluent_natural")):
    res = {k: [] for k in ("natural", "ai_like", "fluent_natural")}
    for kind, view in build_cases(seeds, min_baseline, mix):
        cur = session_signal(view, signals)["current"]
        res[kind].append(None if cur is None else cur["score"])
    return res


def summarize(res):
    def pct(xs, f):
        xs = [x for x in xs if x is not None]
        return sum(1 for x in xs if f(x)) / len(xs) if xs else float("nan")
    return {
        "natural_low(<=3)": pct(res["natural"], lambda s: s <= 3),
        "natural_false_high(>=6)": pct(res["natural"], lambda s: s >= 6),
        "ai_high(>=6)": pct(res["ai_like"], lambda s: s >= 6),
        "ai_missed_low(<=3)": pct(res["ai_like"], lambda s: s <= 3),
        "fluent_false_high(>=6)": pct(res["fluent_natural"], lambda s: s >= 6),
        "mean_natural": statistics.mean([x for x in res["natural"] if x is not None]),
        "mean_ai": statistics.mean([x for x in res["ai_like"] if x is not None]),
        "mean_fluent": statistics.mean([x for x in res["fluent_natural"] if x is not None]),
        "n": {k: len([x for x in v if x is not None]) for k, v in res.items()},
    }


def objective(res):
    s = summarize(res)
    # Good demo: natural reads low, AI-like reads high; hard negatives only lightly penalised.
    return 0.4 * s["natural_low(<=3)"] + 0.4 * s["ai_high(>=6)"] - 0.1 * s["fluent_false_high(>=6)"] - 0.1 * s["natural_false_high(>=6)"]


def random_signals(rng):
    w = [rng.uniform(0.05, 1.0) for _ in range(3)]
    total = sum(w)
    return {
        "long_pauses_per_100_words": (w[0] / total, -1, rng.uniform(0.3, 1.0)),
        "words_per_minute": (w[1] / total, +1, rng.uniform(0.15, 0.6)),
        "filler_rate_per_100_words": (w[2] / total * 0.5, -1, rng.uniform(0.5, 1.0)),
        "self_corrections_per_100_words": (0.0, -1, 1.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=1500)
    ap.add_argument("--train-seeds", type=int, default=150)
    ap.add_argument("--test-seeds", type=int, default=400)
    args = ap.parse_args()
    train = tuple(range(1000, 1000 + args.train_seeds))
    test = tuple(range(50000, 50000 + args.test_seeds))

    print("current defaults, test set:")
    print(json.dumps(summarize(evaluate(SIGNALS, test)), indent=1))

    rng = random.Random(7)
    best, best_score = SIGNALS, objective(evaluate(SIGNALS, train))
    for i in range(args.trials):
        cand = random_signals(rng)
        sc = objective(evaluate(cand, train))
        if sc > best_score:
            best, best_score = cand, sc
            print(f"  trial {i}: train objective {sc:.3f}")
    print("\nBEST SIGNALS:")
    for k, v in best.items():
        print(f'    "{k}": ({v[0]:.3f}, {v[1]:+d}, {v[2]:.2f}),')
    print("\nHELD-OUT test set (never seen by the search):")
    print(json.dumps(summarize(evaluate(best, test)), indent=1))
    for mb in (2, 3):
        print(f"\nHELD-OUT with min_baseline={mb}:")
        print(json.dumps(summarize(evaluate(best, test, min_baseline=mb)), indent=1))


if __name__ == "__main__":
    main()
