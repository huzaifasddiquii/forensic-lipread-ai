"""Reads names of people.

The lip-reading models learned from English talks. They hardly ever met names like "Huzaifa Siddiqui", so they
replace them by something common that looks similar on the lips. Here the lips get a fair vote instead: at a place
where a name is expected ("my name is ..."), every name of a long list is scored by

    what the model says while looking at the lips   minus   what the same model would say without seeing anything

The difference is the part that really comes from the picture. A name can only win with the evidence of the lips,
and it always stays marked as uncertain, because many names look the same on the lips.
"""
import re
from collections import Counter
from functools import lru_cache

import numpy as np

import config
from evaluation.metrics import alignment
from models.sound_units import SoundUnits
from models.visual_speech_model import AVSR_EOS, FLARE_EOS
from pipeline import decoder
from pipeline.sound_match import WORD, NameTable, backward, forward
from pipeline.sounds import looks, spoken

BEAM = 48               # name beginnings that are followed at the same time while spelling
KEEP, SPELLED = 12, 6   # names that the spelling search returns, and the best of them that are always judged
FIRSTS, FAMILIES, LASTS = 60, 16, 500   # best first names, those of them that differ on the lips, and surnames that are tried after these
SHORT, PAIRS, JUDGED = 20, 250, 5       # single names kept, whole names kept, and families that both decoders judge, each alone and with three surnames
HOPELESS = -3.0         # when even the best name sounds this much worse than the words read, the decoders are not asked
TAIL = 4                # words after a name that the decoders look at
MODELS = 0.4            # weight of the two decoders. The sounds have weight 1, because the decoders know English spelling but hardly any names
# How much better a name must fit than the words read before: where a name is SURE to come, such as after "my name is", and elsewhere.
# "I am" and "I'm" mostly go on with other words.
MARGIN, MARGIN_SURE, SURE = 12.0, 3.0, 0.6
# After these words a name is likely. The number is how likely, as a share of all sentences that go on from here.
CUES = {"name is": 0.9, "name's": 0.9, "names": 0.3, "i am": 0.05, "i'm": 0.05, "this is": 0.05, "mister": 0.8, "mr": 0.8, "mrs": 0.8, "miss": 0.4,
        "doctor": 0.4, "dr": 0.8, "hello": 0.3, "hi": 0.3, "hey": 0.2, "dear": 0.3, "called": 0.1, "named": 0.7, "meet": 0.1,
        "brother": 0.1, "sister": 0.1, "friend": 0.1, "uncle": 0.2, "aunt": 0.2, "professor": 0.3, "sir": 0.05}
# How people begin when they say who they are. These are looked for in the lips themselves, even if the beginning was misread.
OPENINGS = {"my name is": 0.9, "hi my name is": 0.9, "hello my name is": 0.9, "i am": 0.3, "i'm": 0.3, "hi i'm": 0.6, "hello i'm": 0.6, "hello i am": 0.6,
            "myself": 0.5}
CLEAR = 1.0             # evidence per word piece from which an opening counts as seen. Seen ones reach 2 to 4, others stay below 0


def clean(name):
    """Only letters, apostrophes and single spaces."""
    return " ".join(re.sub(r"[^A-Za-z' ]", " ", name).split())


# How much a name counts before looking at the lips, by the heading it stands below in the lists
WEIGHTS = {"Very common": 4.0, "Usual": 1.5, "Known": 1.0, "Less common": 0.25, "Rare": 0.03}


@lru_cache
def lists():
    """(first names, surnames) of all regions and communities, from the two text files in assets/: {name: share of 1}"""
    out = []
    for file in ("first_names.txt", "surnames.txt"):
        weight, found = 1.0, {}
        for line in (config.ASSETS / file).read_text(encoding="utf-8").splitlines():
            if line.startswith("#"):
                weight = next((w for word, w in WEIGHTS.items() if line.startswith("# " + word)), 1.0)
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


class Finder:
    """What the search needs: the sounds of all names, the new output units, and what the models guess without any lips."""

    def __init__(self, models, expected=()):
        self.models, self.expected, self.units = models, tuple(expected), SoundUnits()
        first, last, whole = _typed(self.expected)
        self.typed = {n.title(): _sounds(n) for n in {*first, *last, *whole}}
        self.first, self.last = NameTable({n: spoken(n) for n in lists()[0]}), NameTable({n: spoken(n) for n in lists()[1]})
        self.often = [np.log(list(names.values())) for names in lists()]
        self.usual = [{}, {}]                                   # what looks the same on the lips: the usual spelling
        for names, usual in zip(lists(), self.usual):
            for n in sorted(names, key=lambda n: -names[n]):
                usual.setdefault(looks(spoken(n)[0]), n)
        saved = np.load(config.ASSETS / "blind.npz")                                # the average of many clips
        self.avsr = models.prepare_decoder({"memory": [saved["avsr"][None, None]], "ctc": []})["avsr"]
        self.flare = [saved["flare"][None, None]]

    def by_sound(self, place):
        """The names whose sounds fit best at a place: single names, and first names with surnames. {name: pronunciations}"""
        rest, tables = place.rest.max(0), (self.first, self.last)
        ends = [place.ends(table, self.units) for table in tables]
        out = {table.names[i]: spoken(table.names[i]) for table, e, often in zip(tables, ends, self.often) for i in np.argsort(-(e + rest).max(1) - often)[:SHORT]}
        first = {}                                              # the best first names that differ on the lips
        for i in np.argsort(-ends[0].max(1) - self.often[0])[:FIRSTS]:
            first.setdefault(looks(spoken(self.first.names[i])[0]), i)
        first = list(first.values())[:FAMILIES]
        # surnames that fit after any of them. A beat may reach from the first name into the surname, so each pair is then tried as one word
        after = place.ends(self.last, self.units, (ends[0][first] + self.often[0][first, None]).max(0))
        last = np.argsort(-(after + rest).max(1) - self.often[1])[:LASTS]
        whole = {n: _sounds(n)[:2] for n in (f"{self.first.names[i]} {self.last.names[j]}" for i in first for j in last)}
        value = {n: f + cost(n) for n, (f, _) in place.fit(self.units, whole).items()}
        return out | {n: whole[n] for n in sorted(value, key=lambda n: -value[n])[:PAIRS]}

    def show(self, name):
        """The usual spelling of a name. Typed names stay as they are."""
        words = name.split()
        if any(w.lower() in " ".join(self.expected).lower().split() for w in words):
            return name
        kinds = [0, 1] if len(words) > 1 else [0 if words[0] in lists()[0] else 1]
        return " ".join(self.usual[k].get(looks(spoken(w)[0]), w) for k, w in zip(kinds, words))

    def by_spelling(self, enc, before):
        """Names that the Auto-AVSR decoder can spell while it watches the lips. Finds names that are also English words."""
        first, surname, full = _trees(self.expected)
        alive, done = [([AVSR_EOS] + decoder.avsr_ids(before), 0.0, tree, tree is first, "") for tree in (first, surname, full) if tree], {}
        while alive:
            ys, nxt = np.array([a[0] for a in alive], np.int64), []                     # all beginnings have the same length
            gain = self.models.next_avsr(ys, enc["avsr"]) - self.models.next_avsr(ys, self.avsr)
            for (ids, score, node, goes_on, name), g in zip(alive, gain):
                for token, child in node.items():
                    s, new = score + g[token], ids + [token]
                    if child:
                        nxt.append((new, s, child, goes_on, name))
                    if child.name:
                        whole, s = f"{name} {child.name}".strip(), s + child.cost
                        done[whole] = max(s, done.get(whole, -np.inf))
                        if goes_on and not name:
                            nxt.append((new, s, surname, False, whole))
            alive = sorted(nxt, key=lambda a: -a[1] - a[2].best)[:BEAM]
            if len(done) >= KEEP and alive and alive[0][1] < sorted(done.values())[-KEEP] - 10:
                break
        return sorted(done, key=lambda n: -done[n])[:KEEP]

    def by_models(self, enc, before, names, after, old):
        """What both decoders say about whole sentences: (one number per name, number of the old sentence).

        For a name, what they would say without any lips is taken off. The old sentence keeps it, as in normal reading.
        """
        votes = [(decoder.avsr_ids, self.models.next_avsr, enc["avsr"], self.avsr, AVSR_EOS)]
        if enc["flare"]:
            votes.append((decoder.flare_ids, self.models.next_flare, enc["flare"], self.flare, FLARE_EOS))
        texts = [" ".join(x for x in (before, n, a) if x).split() for n, a in zip(names, after)] + [old.split()]
        cut = max(0, min(len(a.split()) for a in after) - TAIL)                     # words far behind the name are the same everywhere
        texts, short = [" ".join(t[:len(t) - cut]) for t in texts], [f"{before} {n}".strip() for n in names]
        total = np.zeros(len(texts))
        for ids, step, seen, unseen, end in votes:
            real = decoder.score_texts(lambda y: step(y, seen), [ids(t) for t in texts], end, end)
            guess = decoder.score_texts(lambda y: step(y, unseen), [ids(t) for t in short], end, end)
            total += [sum(r[:-1] if cut else r) for r in real]
            skip = len(ids(before)) if before else 0
            total[:-1] -= [sum(g[skip:-1]) for g in guess]
        return total[:-1] / len(votes), total[-1] / len(votes)


class Place:
    """One place in a sentence where a name may be, and what CTC says about the words around it.

    Only where the new sentence differs from the one that was read (text), beats and words get a credit.
    """

    def __init__(self, enc, before, rests, text):
        self.enc, self.words, words = enc, text.split(), before.split()
        self.same = next((i for i, (a, b) in enumerate(zip(words, self.words)) if a != b), min(len(words), len(self.words)))
        self.ctc = np.logaddexp.reduce(enc["ctc"]) - np.log(len(enc["ctc"]))
        self.blank, self.begin = self.ctc[:, 0], forward(self.ctc, decoder.avsr_ids(" ".join(words[:self.same])))
        self.start = forward(self.ctc, decoder.avsr_ids(" ".join(words[self.same:])), WORD, self.begin)
        self.after = list(dict.fromkeys(" ".join(r[k:]) for r in rests[:4] for k in range(min(8, len(r) + 1))))
        self.rest = np.array([backward(self.ctc, decoder.avsr_ids(a)) for a in self.after])

    def ends(self, table, units, start=None):
        """When each name of a table can be finished, (names, pictures + 1). start: when it can begin, if not right after the words before."""
        return table.ends(table.look(units, self.enc), self.blank, self.start if start is None else start)

    def fit(self, units, names):
        """{name: (evidence of the lips, the words after it)} for a few names with their pronunciations."""
        table = NameTable(names)
        found = (self.ends(table, units)[:, None] + self.rest[None]).max(2)
        return {n: (float(f.max()), self.after[int(f.argmax())]) for n, f in zip(table.names, found)}

    def instead_of(self, after):
        """(the words that were read where the name goes, the same evidence for them), if these words follow the name"""
        here, end = self.words[self.same:], after.split()
        keep = 0
        while keep < min(len(here), len(end)) and here[-1 - keep] == end[-1 - keep]:
            keep += 1
        replaced, tail = " ".join(here[:len(here) - keep]), " ".join(here[len(here) - keep:])
        return replaced, float(forward(self.ctc, decoder.avsr_ids(tail), start=forward(self.ctc, decoder.avsr_ids(replaced), WORD, self.begin))[-1])


def _sounds(name):
    """Pronunciations of a whole name, with "|" between its words."""
    ways = [()]
    for word in name.split():
        ways = [w + ("|",) * bool(w) + s for w in ways for s in spoken(word)]
    return ways[:6]


def openings(enc):
    """The way of beginning that the lips show best: {words: how likely a name follows}, or nothing."""
    ctc = np.logaddexp.reduce(enc["ctc"]) - np.log(len(enc["ctc"]))
    seen = {}
    for words in OPENINGS:
        ids = decoder.avsr_ids(words)
        seen[words] = forward(ctc, ids, WORD).max() / len(ids)
    best = max(seen, key=seen.get)
    return {best: OPENINGS[best]} if seen[best] > CLEAR else {}


def places(candidates, seen=None):
    """Where a name may be: [(words before it, possible rests of the sentence, how likely a name is there)]"""
    top, found = candidates[0]["score"], dict(seen or {})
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
        rests = rests or [candidates[0]["text"].split()]        # an opening that nobody read: the name may replace any words from the start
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


def read_names(finder, enc, candidates, margin=None):
    """Try to put a name into the best sentence. Returns None or a dict with the new sentence and the other names."""
    if not candidates or not candidates[0]["text"]:
        return None
    best, text = None, candidates[0]["text"]
    tries = [(*p, False) for p in places(candidates, openings(enc))]
    if finder.expected:                                         # typed names may be anywhere in the sentence
        known = {t[0] for t in tries}
        spots = [b for b in (" ".join(text.split()[:i]) for i in disputed(candidates)[:8]) if b not in known]
        tries += [(b, [text.split()[len(b.split()):]], 0.1, True) for b in spots]
    for before, rests, likely, only in tries:
        found = compare(finder, enc, before, rests, likely, only, text)
        if not found:
            continue
        limit = margin if margin is not None else MARGIN_SURE if likely >= SURE else MARGIN
        if found["gain"] > limit and (best is None or found["gain"] > best["gain"]):
            best = found
    return best


def compare(finder, enc, before, rests, likely, only_typed, text):
    """The names that fit best at one place, against the sentence that was read there."""
    place, prior = Place(enc, before, rests, text), lambda n: cost(n, finder.expected) + np.log(likely)               # noqa: E731
    sounds, spelled = dict(finder.typed) if only_typed else finder.by_sound(place) | finder.typed, []
    found = place.fit(finder.units, sounds)
    if not found:
        return None
    best = max(found, key=lambda n: found[n][0] + prior(n))
    if found[best][0] + prior(best) - place.instead_of(found[best][1])[1] < HOPELESS:
        return None
    if not only_typed:
        spelled = [n for n in finder.by_spelling(enc, before) if n not in sounds]
        if spelled:
            sounds.update({n: _sounds(n) for n in spelled})
            found.update(place.fit(finder.units, {n: sounds[n] for n in spelled}))
    value = {n: f[0] + prior(n) for n, f in found.items()}

    # Names that look the same count as one: their chances add up, and the usual spelling is shown. A first name may stand alone
    # or with a surname. "Some surname, but which?" is likelier than each single surname, so the best ones get a bonus.
    families, good = {}, set(spelled[:SPELLED])
    for n in value:
        group = families.setdefault(looks(spoken(n.split()[0])[0]), ({}, {}))[" " in n]
        group.setdefault(looks(sounds[n][0]), []).append(n)
    chosen = []
    for family in families.values():
        picked = []
        for part, many in zip(family, (1, 3)):
            groups = sorted(((np.logaddexp.reduce([value[n] for n in g]), sorted(g, key=lambda n: -prior(n))) for g in part.values()), key=lambda x: -x[0])
            bonus = np.logaddexp.reduce([v for v, _ in groups]) - groups[0][0] if groups else 0
            picked += [(v + bonus, g) for i, (v, g) in enumerate(groups) if i < many or good & set(g)]
        chosen.append(picked)
    chosen.sort(key=lambda c: -max(v for v, _ in c))
    chosen = [x for i, c in enumerate(chosen) for x in c if i < JUDGED or good & set(x[1])]
    names, after = [g[0] for _, g in chosen], [found[g[0]][1] for _, g in chosen]

    models, old = finder.by_models(enc, before, [n.lower() for n in names], after, text)
    score = np.array([v for v, _ in chosen]) + MODELS * models
    order = np.argsort(-score)
    top = int(order[0])
    replaced, was = place.instead_of(after[top])
    was += np.log(1 - likely) + MODELS * old
    name, others = finder.show(names[top]), [finder.show(names[i]) for i in order[1:]]
    picked, per_first = [], Counter()                           # two other spellings, then other names, so that one first name does not fill the list
    for n in dict.fromkeys(chosen[top][1][:3] + others):
        first = looks(spoken(n.split()[0])[0])
        if n != name and per_first[first] < 3 and not (len(picked) == 2 and n in chosen[top][1]):
            picked.append(n)
            per_first[first] += 1
    return {"before": before, "name": name, "after": after[top], "gain": round(float(np.logaddexp.reduce(score) - was), 2),
            "others": picked[:6], "typed": any(p.lower() in " ".join(finder.expected).lower().split() for p in name.split()),
            "replaced": replaced, "scores": [round(float(score[i] - score[top]), 2) for i in order[1:6]]}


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
