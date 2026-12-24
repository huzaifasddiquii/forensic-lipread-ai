"""From candidate sentences to labeled words, and from words to a conversation."""
import json

import numpy as np

import config
from evaluation.metrics import alignment
from pipeline import decoder

LABELS = ("Recognised", "Uncertain", "Unintelligible")
TEMPERATURE = 3.0
MIN_SHARE = 0.8             # a recognised word must hold at least this share of the candidate list
_calibration = None


def calibration():
    """Numbers fitted by evaluation/calibrate.py on clips with known sentences."""
    global _calibration
    if _calibration is None:
        path = config.ASSETS / "calibration.json"
        _calibration = json.loads(path.read_text()) if path.exists() else {}
    return _calibration


def features(share, agreement, evidence):
    """What the certainty of a word is based on.

    share      how much of the candidate list (weighted by score) contains this word at this place
    agreement  how many of the models chose this word on their own (0, 0.5 or 1)
    evidence   how clearly the lips fit this word at its moment (average log-probability, 0 is perfect)
    """
    share = min(max(share, 0.01), 0.995)
    return [np.log(share / (1 - share)), agreement, max(evidence if evidence is not None else -3.0, -6.0)]


def chance_right(row, kind):
    fit = calibration().get(kind)
    if not fit:
        return None
    z = fit["intercept"] + sum(w * x for w, x in zip(fit["weights"], row))
    return float(1 / (1 + np.exp(-z)))


def undisputed(row):
    """False while another candidate is still a serious rival, such as 'b' against 'p', which look the same."""
    return row[0] >= np.log(MIN_SHARE / (1 - MIN_SHARE))


def label_of(chance, kind, row):
    if chance is None:
        return LABELS[1]
    upper, lower = calibration()[kind]["limits"]
    return LABELS[2] if chance < lower else LABELS[0] if chance >= upper and undisputed(row) else LABELS[1]


def words_of(candidates, favorites, enc, first_frame, kind):
    """Labeled, timed words of the best candidate, each with its alternatives."""
    best = candidates[0]["text"].split()
    if not best:
        return []
    scores = np.array([c["score"] for c in candidates])
    shares = np.exp((scores - scores.max()) / TEMPERATURE)
    shares /= shares.sum()
    votes = [{} for _ in best]
    for c, s in zip(candidates, shares):
        for i, j in alignment(best, words := c["text"].split()):
            if i is not None:
                w = words[j] if j is not None else ""
                votes[i][w] = votes[i].get(w, 0) + float(s)
    chosen = np.zeros(len(best))
    for text in favorites.values():
        for i, j in alignment(best, words := text.split()):
            if i is not None and j is not None:
                chosen[i] += best[i] == words[j]
                votes[i].setdefault(words[j], 0.0)
    out = []
    for i, (a, b, evidence) in enumerate(decoder.word_times(enc, " ".join(best))):
        row = features(votes[i][best[i]], chosen[i] / len(favorites), evidence)
        chance = chance_right(row, kind)
        others = sorted(((w, s) for w, s in votes[i].items() if w and w != best[i]), key=lambda v: -v[1])[:3]
        out.append({"text": best[i], "start": round(float(first_frame + a) / config.FPS, 2),
                    "end": round(float(first_frame + b) / config.FPS, 2), "label": label_of(chance, kind, row),
                    "chance": None if chance is None else round(chance, 3),
                    "lip_evidence": None if evidence is None else round(evidence, 3),
                    "agreement": round(float(chosen[i] / len(favorites)), 2),
                    "alternatives": [{"text": w, "share": round(s, 3)} for w, s in others],
                    "features": [round(float(x), 4) for x in row]})
    return out


def plain(words, mark=True):
    """Text for people. Unclear words are never printed as if they were read."""
    if not mark:
        return " ".join(w["text"] for w in words)
    return " ".join("[unclear]" if w["label"] == LABELS[2] else w["text"] + ("(?)" if w["label"] == LABELS[1] else "")
                    for w in words)


def conversation(segments):
    """Join pieces of the same person that follow each other, and order everything by time."""
    # the words say more exactly when somebody spoke than the lip movement does
    exact = [{**s, "start": s["words"][0]["start"], "end": s["words"][-1]["end"]} if s["words"] else s for s in segments]
    turns = []
    for s in sorted(exact, key=lambda s: (s["clip"], s["start"])):
        last = turns[-1] if turns else None
        if last and last["person"] == s["person"] and last["clip"] == s["clip"] and s["start"] - last["end"] < 1.0:
            last["end"] = max(last["end"], s["end"])
            last["words"] += s["words"]
            last["segments"].append(s["detail"])
        else:
            turns.append({"clip": s["clip"], "person": s["person"], "start": s["start"], "end": s["end"],
                          "words": list(s["words"]), "segments": [s["detail"]]})
    for t in turns:
        t["at_the_same_time"] = any(o is not t and o["clip"] == t["clip"] and
                                    min(o["end"], t["end"]) - max(o["start"], t["start"]) > 0.5 for o in turns)
    return turns
