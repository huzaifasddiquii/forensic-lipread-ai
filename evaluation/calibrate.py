"""Turn word evidence into an honest chance of being right, using clips with known sentences.

    python -m evaluation.calibrate outputs/eval/clips.json [more clips.json files]

Fits a small logistic regression and tests it leave-one-clip-out: every word is judged by a fit that never saw
its clip. The label limits and the numbers shown in the app come from that test, not from the training fit.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import config
from pipeline.transcript_generator import undisputed

MIN_WORDS = 50


def fit(x, y, ridge=1.0):
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = np.column_stack([np.ones(len(x)), (x - mean) / std])
    w, penalty = np.zeros(z.shape[1]), np.diag([0.0] + [ridge] * x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-z @ w))
        step = np.linalg.solve(z.T @ (z * (p * (1 - p) + 1e-9)[:, None]) + penalty, z.T @ (y - p) - penalty @ w)
        w += step
        if np.abs(step).max() < 1e-7:
            break
    weights = w[1:] / std
    return weights, float(w[0] - weights @ mean)


def chance(x, model):
    return 1 / (1 + np.exp(-(x @ model[0] + model[1])))


def calibrate(clips):
    x = np.array([w["features"] for c in clips for w in c["words"]], float)
    y = np.array([w["right"] for c in clips for w in c["words"]], float)
    owner = np.array([i for i, c in enumerate(clips) for _ in c["words"]])
    held = np.empty(len(y))
    for i in np.unique(owner):
        held[owner == i] = chance(x[owner == i], fit(x[owner != i], y[owner != i]))
    # Recognised: the lowest limit that keeps at least 93% of such words right in the held-out test
    grid = np.arange(0.75, 0.96, 0.01)              # never call a word recognised below an estimated 75%
    clear = np.array([undisputed(row) for row in x])
    good = [g for g in grid if (m := (held >= g) & clear).sum() >= 20 and y[m].mean() >= 0.93]
    upper = float(good[0]) if good else 0.95
    lower = min(0.45, upper - 0.05)
    sure = (held >= upper) & clear
    groups = {"Recognised": sure, "Uncertain": (held >= lower) & ~sure, "Unintelligible": held < lower}
    edges = [0, 0.3, 0.5, 0.7, 0.8, 0.9, 1.001]
    table = [{"predicted": round(float(held[m].mean()), 3), "right": round(float(y[m].mean()), 3), "words": int(m.sum())}
             for a, b in zip(edges, edges[1:]) if (m := (held >= a) & (held < b)).any()]
    weights, intercept = fit(x, y)
    return {"weights": [round(float(w), 5) for w in weights], "intercept": round(intercept, 5),
            "limits": [round(upper, 2), round(lower, 2)], "words": len(y), "clips": len(clips),
            "labels": {k: {"words": int(m.sum()), "right": round(float(y[m].mean()), 3) if m.any() else None}
                       for k, m in groups.items()},
            "average_gap": round(float(sum(abs(r["predicted"] - r["right"]) * r["words"] for r in table) / len(y)), 3),
            "reliability": table}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--engine", default="best", help="which engine produced the open-mode clips")
    args = ap.parse_args()
    by_kind = defaultdict(list)
    for path in args.clips:
        for c in json.loads(Path(path).read_text()):
            by_kind["commands" if c["mode"] == "commands" else args.engine].append(c)
    out = config.ASSETS / "calibration.json"
    data = json.loads(out.read_text()) if out.exists() else {}
    for kind, clips in by_kind.items():
        n = sum(len(c["words"]) for c in clips)
        if n < MIN_WORDS:
            print(f"{kind}: only {n} words, at least {MIN_WORDS} are needed. Not changed.")
            continue
        data[kind] = calibrate(clips)
        print(kind, json.dumps(data[kind], indent=1))
    out.write_text(json.dumps(data, indent=1))
    print("Saved to", out)


if __name__ == "__main__":
    main()
