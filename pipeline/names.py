"""Reads names of people.

The lip-reading models learned from English talks. They hardly ever met names like "Huzaifa Siddiqui", so they
replace them by something common that looks similar on the lips. Here the lips get a fair vote instead: at a place
where a name is expected ("my name is ..."), every name of a long list is scored by

    what the model says while looking at the lips   minus   what the same model would say without seeing anything

The difference is the part that really comes from the picture. A name can only win with the evidence of the lips,
and it always stays marked as uncertain, because many names look the same on the lips.
"""
import re
from functools import lru_cache

import numpy as np

import config
from evaluation.metrics import alignment
from models.visual_speech_model import AVSR_EOS, FLARE_EOS
from pipeline import decoder

BEAM = 48               # name beginnings that are followed at the same time
KEEP = 12               # finished names that get a full sentence
# How much better a sentence with a name must be. At 31 random places without any name the best false name reached 3.8.
MARGIN, MARGIN_AFTER_CUE = 4.0, 2.0
SURE_CUE = 0.5          # cues at least this likely use the second margin

# After these words a name is likely. The number is how likely, as a share of all sentences that go on from here.
CUES = {"name is": 0.9, "name's": 0.9, "names": 0.3, "i am": 0.05, "i'm": 0.05, "this is": 0.05, "mister": 0.8, "mr": 0.8, "mrs": 0.8, "miss": 0.4,
        "doctor": 0.4, "dr": 0.8, "hello": 0.3, "hi": 0.3, "hey": 0.2, "dear": 0.3, "called": 0.1, "named": 0.7, "meet": 0.1,
        "brother": 0.1, "sister": 0.1, "friend": 0.1, "uncle": 0.2, "aunt": 0.2, "professor": 0.3, "sir": 0.05, "and i'm": 0.1}


def clean(name):
    """Only letters, apostrophes and single spaces."""
    return " ".join(re.sub(r"[^A-Za-z' ]", " ", name).split())


@lru_cache
def lists():
    """(first names, surnames) of all regions and communities, from the two text files in assets/: {name: share of 1}

    Names below a line that starts with "# More" are rarer. Each of them counts a quarter as much.
    """
    out = []
    for file in ("first_names.txt", "surnames.txt"):
        weight, found = 1.0, {}
        for line in (config.ASSETS / file).read_text(encoding="utf-8").splitlines():
            if line.startswith("#"):
                weight = 0.25 if line.startswith("# More") else weight
            else:
                found.update({w: weight for w in line.split() if w not in found})
        total = sum(found.values())
        out.append({w: v / total for w, v in found.items()})
    return out


@lru_cache(maxsize=8)
def _typed(expected):
    """(first names, surnames, whole names) among the names typed by the user, as lower-case sets."""
    whole = [clean(n).lower() for n in expected if clean(n)]
    first, last = lists()
    known_last = {n.lower() for n in last} - {n.lower() for n in first}
    single = {n for n in whole if " " not in n}
    return ({n.split()[0] for n in whole if " " in n} | (single - known_last), {n.split()[-1] for n in whole if " " in n} | (single & known_last),
            {n for n in whole if " " in n})


def cost(name, expected=()):
    """How likely this name is before looking at the lips, as a logarithm. Typed names are far more likely than the others."""
    lower, (first, last, whole) = name.lower(), _typed(tuple(expected))
    typed = len(first) + len(last) + len(whole)
    if lower in whole:
        return np.log(0.5 / typed)
    total, words = 0.0, name.split()
    for k, word in enumerate(words):
        table, mine = (lists()[0], first) if k == 0 else (lists()[1], last)
        if len(words) == 1 and lower not in first and word not in table:            # a surname alone, as in "Mister Khan"
            table, mine = lists()[1], last
        total += np.log(0.5 / typed) if word.lower() in mine else np.log(table.get(word, 1e-6) * (0.5 if typed else 1))
    return total


class _Node(dict):
    """One step in a tree of word pieces. best: cost of the likeliest name below, so it is not dropped too early."""
    __slots__ = ("name", "cost", "best")

    def __init__(self):
        super().__init__()
        self.name, self.cost, self.best = None, 0.0, -np.inf


def _tree(weighted):
    """weighted: {name: log-probability of the name}"""
    root = _Node()
    for name, cost in weighted.items():
        ids = decoder.avsr_ids(name)
        if 1 in ids:                    # a letter the model does not know
            continue
        node = root
        node.best = max(node.best, cost)
        for i in ids:
            node = node.setdefault(i, _Node())
            node.best = max(node.best, cost)
        if node.name is None or cost > node.cost:
            node.name, node.cost = name, cost
    return root


@lru_cache(maxsize=8)
def _trees(expected=(), only_expected=False):
    """Trees of (first names, surnames, whole typed names)"""
    first, last, whole = _typed(expected)
    a, b = ({}, {}) if only_expected else ({n: np.log(v) for n, v in t.items()} for t in lists())
    typed = np.log(0.5 / max(1, len(first) + len(last) + len(whole)))
    a.update({n.title(): typed for n in first})
    b.update({n.title(): typed for n in last})
    return _tree(a), _tree(b), _tree({n.title(): typed for n in whole})


class Blind:
    """The decoders without any lips: they see only the average of many clips."""

    def __init__(self, models):
        self.models, saved = models, np.load(config.ASSETS / "blind.npz")
        self.avsr = models.prepare_decoder({"memory": [saved["avsr"][None, None]], "ctc": []})["avsr"]
        self.flare = [saved["flare"][None, None]]


def search(models, enc, blind, before, expected=(), only_expected=False, beam=BEAM, keep=KEEP):
    """All names that fit after the words 'before'. Returns [(name, gain)], best first.

    gain: evidence of the lips for this name plus how common such a name is, both as logarithms.
    """
    first, surname, full = _trees(tuple(expected), only_expected)
    start = [AVSR_EOS] + decoder.avsr_ids(before)
    alive, done = [(start, 0.0, tree, tree is first, "") for tree in (first, surname, full) if tree], {}
    half = np.log(0.5)
    while alive:
        ys, nxt = np.array([a[0] for a in alive], np.int64), []         # all prefixes have the same length
        gain = models.next_avsr(ys, enc["avsr"]) - models.next_avsr(ys, blind.avsr)
        for (ids, score, node, goes_on, name), g in zip(alive, gain):
            for token, child in node.items():
                s, new = score + g[token], ids + [token]
                if child:
                    nxt.append((new, s, child, goes_on, name))
                if child.name:
                    whole, s = f"{name} {child.name}".strip(), s + child.cost + half
                    done[whole] = max(s, done.get(whole, -np.inf))
                    if goes_on and not name:
                        nxt.append((new, s, surname, False, whole))
        alive = sorted(nxt, key=lambda a: -a[1] - a[2].best)[:beam]
        if len(done) >= keep and alive and alive[0][1] < sorted(done.values())[-keep] - 10:
            break
    out, same = [], {}
    for name, gain in sorted(done.items(), key=lambda d: -d[1]):    # different first names, so there is a real choice
        first_part = name.split()[0]
        same[first_part] = same.get(first_part, 0) + 1
        if same[first_part] <= 4:
            out.append((name, gain))
    return out[:keep]


def _span(ids, before, name):
    """Which tokens of the sentence belong to the name."""
    a = len(ids(before)) if before else 0
    return a, a + len(ids(name))


def judge(models, enc, blind, sentences):
    """Evidence for whole sentences. sentences: [(before, name or "", after, extra)], a name is freed from the blind guess.

    Without a name the model's own expectation counts, as usual. With a name it is replaced by 'extra', the logarithm
    of how likely this name is, because the model knows English talks but not names.
    """
    texts = [" ".join(x for x in (b, n, a) if x) for b, n, a, _ in sentences]
    votes = [(decoder.avsr_ids, models.next_avsr, enc["avsr"], blind.avsr, AVSR_EOS, 1 - config.FLARE_WEIGHT)]
    if enc["flare"]:
        votes.append((decoder.flare_ids, models.next_flare, enc["flare"], blind.flare, FLARE_EOS, config.FLARE_WEIGHT))
    total, weight = np.zeros(len(texts)), sum(v[-1] for v in votes)
    for ids, step, seen, unseen, end, w in votes:
        real = decoder.score_texts(lambda y: step(y, seen), [ids(t) for t in texts], end, end)
        named = [i for i, s in enumerate(sentences) if s[1]]
        # only the part up to the end of the name matters for the blind guess
        short = decoder.score_texts(lambda y: step(y, unseen), [ids(f"{sentences[i][0]} {sentences[i][1]}".strip()) for i in named], end, end)
        for i in range(len(texts)):
            total[i] += w / weight * (sum(real[i]) + sentences[i][3])
        for i, guess in zip(named, short):
            a, b = _span(ids, sentences[i][0], sentences[i][1])
            total[i] -= w / weight * sum(guess[a:b])
    return total


def places(candidates):
    """Where a name may be: [(words before it, possible rests of the sentence, how likely a name is there)]"""
    top, found = candidates[0]["score"], {}
    for c in candidates[:4]:
        words = c["text"].split()
        if c["score"] < top - 10:
            continue
        for i in range(1, len(words) + 1):
            likely = CUES.get(" ".join(words[max(0, i - 2):i])) or CUES.get(words[i - 1])
            if likely:
                found.setdefault(" ".join(words[:i]), likely)
    out = []
    for before, likely in found.items():
        rests = [c["text"].split()[len(before.split()):] for c in candidates if (c["text"] + " ").startswith(before + " ")]
        if likely < 0.15 and len({" ".join(r[:2]) for r in rests[:5]}) < 2:
            continue                                            # all candidates agree on what comes next: no riddle here
        out.append((before, rests, likely))
    return sorted(out, key=lambda p: -p[2])[:2]


def disputed(candidates):
    """Positions in the best sentence where the candidates do not agree on the next word. A misread name is always one."""
    words, top = candidates[0]["text"].split(), candidates[0]["score"]
    weight = np.exp([(c["score"] - top) / 3 for c in candidates])
    same = np.zeros(len(words))
    for c, w in zip(candidates, weight):
        other = c["text"].split()
        for i, j in alignment(words, other):
            if i is not None and j is not None and words[i] == other[j]:
                same[i] += w
    return [i for i in range(len(words)) if same[i] < 0.9 * weight.sum()]


def read_names(models, enc, blind, candidates, expected=(), margin=None):
    """Try to put a name into the best sentence. Returns None or a dict with the new sentence and the other names."""
    if not candidates or not candidates[0]["text"]:
        return None
    tries = [(*p, False) for p in places(candidates)]
    if expected:                                                # typed names may be anywhere in the sentence
        words, known = candidates[0]["text"].split(), {t[0] for t in tries}
        spots = [b for b in (" ".join(words[:i]) for i in disputed(candidates)[:8]) if b not in known]
        spots = [(b, found[0][1]) for b in spots if (found := search(models, enc, blind, b, expected, True, keep=1))]
        tries += [(b, [words[len(b.split()):]], 0.1, True) for b, gain in sorted(spots, key=lambda x: -x[1])[:1] if gain > 0]
    best = None
    for before, rests, likely, only in tries:
        found = search(models, enc, blind, before, expected, only)
        if not found:
            continue
        # how many of the old words did the name replace? Try it with the two best names
        ends = list(dict.fromkeys(" ".join(r[k:]) for r in rests[:4] for k in range(0, min(6, len(r) + 1))))
        odds = {n: g for n, g in found}
        prior = {n: cost(n, expected) + np.log(likely) for n in odds}
        first = [(before, n.lower(), e, prior[n]) for n, _ in found[:2] for e in ends]
        score = judge(models, enc, blind, first)
        after = first[int(score.argmax())][2]
        final = [(before, n.lower(), after, prior[n]) for n in odds]
        old = [(c["text"], "", "", np.log(1 - likely)) for c in candidates[:2]]
        score = judge(models, enc, blind, final + old)
        order = np.argsort(-score[:len(final)])
        gain = float(score[order[0]] - score[len(final):].max())
        names = [list(odds)[i] for i in order]
        limit = margin if margin is not None else MARGIN_AFTER_CUE if likely >= SURE_CUE else MARGIN
        if gain > limit and (best is None or gain > best["gain"]):
            words = candidates[0]["text"].split()
            best = {"before": before, "name": names[0], "after": after, "gain": round(gain, 2), "others": names[1:6],
                    "typed": any(p.lower() in " ".join(expected).lower().split() for p in names[0].split()),
                    "replaced": " ".join(words[len(before.split()):len(words) - len(after.split()) or None]) if candidates[0]["text"].startswith(before) else "",
                    "scores": [round(float(score[i] - score[order[0]]), 2) for i in order[1:6]]}
    return best


def put_in(words, found, enc, first_frame):
    """The word list with the name in place of what was read there before. A name is never marked as recognised."""
    name, old = found["name"].split(), [w["text"] for w in words]
    before, after = found["before"].split(), found["after"].split()
    text = before + [n.lower() for n in name] + after
    partner = {i: j for i, j in alignment(text, old) if i is not None and j is not None}
    out = []
    for i, (a, b, evidence) in enumerate(decoder.word_times(enc, " ".join(text))):
        k = i - len(before)
        part, j = name[k] if 0 <= k < len(name) else None, partner.get(i)
        w = {"text": part or text[i], "start": round(float(first_frame + a) / config.FPS, 2),
             "end": round(float(first_frame + b) / config.FPS, 2), "label": "Uncertain", "chance": None,
             "lip_evidence": None if evidence is None else round(evidence, 3), "agreement": 0.0, "alternatives": [], "features": []}
        if part:
            others = [n.split()[k] for n in found["others"] if len(n.split()) > k]
            others += [found["replaced"]] if k == 0 and found["replaced"] else []
            w["alternatives"] = [{"text": t, "share": None} for t in dict.fromkeys(others) if t.lower() != part.lower()][:4]
            w["name"] = True
        elif j is not None and old[j] == text[i]:
            w = {**words[j], "start": w["start"], "end": w["end"]}
        out.append(w)
    return out
