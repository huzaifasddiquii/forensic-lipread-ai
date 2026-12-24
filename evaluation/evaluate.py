"""Measure accuracy on your own clips with known sentences.

    python -m evaluation.evaluate labels.csv --out outputs/eval

labels.csv has the columns: file, text  (and optionally: set, speaker, mode)
  set      a name for a group of clips, scored separately
  speaker  needed to prove that no person is in both the tuning clips and the test clips
  mode     open (default) or commands
"""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

import config
from evaluation.metrics import alignment, cer, distance, tidy, wer
from models.visual_speech_model import LipReadingModels
from pipeline.inference import read_clip
from pipeline.preprocessing import scan_clip
from pipeline.transcript_generator import conversation, plain


def rows_of(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["file"] = str((Path(path).parent / r["file"]).resolve())
    return rows


def run_one(models, row, scan=None):
    started = time.time()
    scan = scan or scan_clip(row["file"])
    scanned = time.time()
    mode = row.get("mode") or "open"
    words, each = [], {}
    if scan.people:
        main = max(scan.people, key=lambda p: p.seconds)            # test clips show one main speaker
        pieces = read_clip(models, scan, [main], mode)
        for turn in conversation(pieces):
            words += turn["words"]
        for p in sorted(pieces, key=lambda p: p["start"]):
            for name, text in p["detail"]["each_model"].items():
                each[name] = (each.get(name, "") + " " + text).strip()
    truth, guess = tidy(row["text"]).split(), []
    owner = []                                                      # one spoken word can be several tidy words
    for i, w in enumerate(words):
        for part in tidy(w["text"]).split():
            guess.append(part)
            owner.append(i)
    right = [True] * len(words)
    for i, j in alignment(truth, guess):
        if j is not None and (i is None or truth[i] != guess[j]):
            right[owner[j]] = False
    return {"file": Path(row["file"]).name, "set": row.get("set") or "all", "speaker": row.get("speaker", ""), "mode": mode,
            "seconds": round(scan.duration, 2), "truth": row["text"], "read": plain(words, mark=False), "each_model": each,
            "errors": distance(truth, guess), "true_words": len(truth), "scan_time": round(scanned - started, 2),
            "read_time": round(time.time() - scanned, 2),
            "words": [{k: w[k] for k in ("text", "label", "chance", "features")} | {"right": r} for w, r in zip(words, right)]}


def summary(results, rng=np.random.default_rng(0)):
    truths, guesses = [r["truth"] for r in results], [r["read"] for r in results]
    e, n = np.array([r["errors"] for r in results]), np.array([r["true_words"] for r in results])
    pick = rng.integers(0, len(e), (4000, len(e)))                  # bootstrap over clips
    lo, hi = np.percentile(e[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])
    out = {"clips": len(results), "words": int(n.sum()), "wer": round(wer(truths, guesses), 4),
           "wer_95_percent_range": [round(float(lo), 4), round(float(hi), 4)], "cer": round(cer(truths, guesses), 4),
           "seconds_needed_per_second_of_video": round(sum(r["scan_time"] + r["read_time"] for r in results) /
                                                       sum(r["seconds"] for r in results), 2)}
    names = sorted({m for r in results for m in r["each_model"]})
    if len(names) > 1:
        out["wer_of_each_model"] = {m: round(wer(truths, [r["each_model"].get(m, "") for r in results]), 4) for m in names}
    labels = {}
    for r in results:
        for w in r["words"]:
            labels.setdefault(w["label"], []).append(w["right"])
    out["labels"] = {k: {"words": len(v), "right": round(float(np.mean(v)), 3)} for k, v in labels.items()}
    return out


def evaluate(rows, engine="best"):
    models, results = LipReadingModels(engine), []
    for row in rows:
        r = run_one(models, row)
        results.append(r)
        print(f"{r['errors']:3d}/{r['true_words']:<3d} {r['file']}: {r['read']}", flush=True)
    sets = {}
    for r in results:
        sets.setdefault((r["set"], r["mode"]), []).append(r)
    report = {"engine": engine, "flare_weight": config.FLARE_WEIGHT, "device": models.device,
              "machine": f"{platform.machine()}, {config.THREADS} threads",
              "sets": {f"{s} ({m})": summary(v) for (s, m), v in sets.items()},
              "all_open": summary([r for r in results if r["mode"] == "open"]) if any(r["mode"] == "open" for r in results) else None}
    return report, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--engine", choices=config.ENGINES, default="best")
    ap.add_argument("--out", default="outputs/eval")
    args = ap.parse_args()
    report, results = evaluate(rows_of(args.labels), args.engine)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "clips.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
