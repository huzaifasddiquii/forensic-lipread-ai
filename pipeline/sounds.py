"""How words and names are spoken: spelling -> sounds.

Romanised Indian, Arabic and Persian names follow simple rules ("Siddiqui" ends like "key", "Shaikh" has one long
"ay"), which English dictionaries get wrong.
Western names whose spelling follows no rule come from assets/spoken.txt, made with the CMU Pronouncing Dictionary.
"""
import re
from functools import lru_cache

import config

PHONES = ("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH").split()
VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW a e u ai au".split())
# Where the spelling leaves the sound open, a group stands for all of its members.
GROUPS = {"a": ("AA", "AH", "AE"), "e": ("EH", "EY"), "u": ("UH", "UW"), "ai": ("EY", "AY", "AE"), "au": ("AW", "OW", "AO"), "v": ("V", "W"), "th": ("T", "TH")}
SOUNDS = PHONES + list(GROUPS)          # everything a pronunciation can be made of

# Longest match first.
RULES = [
    ("tch", "CH"), ("chh", "CH"), ("sch", "SH"), ("sh", "SH"), ("ch", "CH"), ("ksh", "K SH"), ("^zh", "ZH"), ("zh", "L"), ("kh", "K"), ("gh", "G"), ("jh", "JH"),
    ("bh", "B"), ("dh", "D"), ("th", "th"), ("ph", "F"), ("ck", "K"), ("ks", "K S"), ("x", "K S"), ("ng$", "NG"), ("ngh$", "NG"),
    ("ique$", "IY K"), ("ose$", "OW S"), ("qu(?=[aeio])", "K"), ("q", "K"), ("a[ai][iy]", "ai"), ("a[iy]", "ai"), ("ei", "ai"), ("ey$", "IY"), ("ey", "ai"),
    ("a[uw](?![aeiou])", "au"), ("ow(?![aeiou])", "au"), ("ou", "u"), ("oo", "UW"), ("ee", "IY"), ("ie$", "IY"), ("ii", "IY"), ("uu", "UW"),
    ("aa", "AA"), ("oh$", "OW"), ("ah$", "a"), ("eh$", "EY"), ("ia", "IY a"), ("iy", "IY Y"), ("a$", "a"), ("a", "a"), ("e$", "e"), ("e", "e"),
    ("i$", "IY"), ("i", "IH"), ("o", "OW"), ("u$", "UW"), ("u", "u"), ("y$", "IY"), ("y(?=[aeiou])", "Y"), ("y", "IY"), ("[vw]", "v"),
    ("c(?=[eiy])", "S"), ("c", "K"), ("j", "JH"), ("b", "B"), ("d", "D"), ("f", "F"), ("g", "G"), ("h", "HH"), ("k", "K"), ("l", "L"),
    ("m", "M"), ("n", "N"), ("p", "P"), ("r", "R"), ("s", "S"), ("t", "T"), ("z", "Z"),
]
_RULES = [(re.compile(a), tuple(b.split())) for a, b in RULES]


@lru_cache
def _known():
    """{word: [pronunciation, ...]} from assets/spoken.txt"""
    out = {}
    for line in (config.ASSETS / "spoken.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            word, *ways = line.split("\t")
            out[word] = [tuple(w.split()) for w in ways]
    return out


def by_rule(word):
    """The pronunciation that the rules give."""
    text = re.sub(r"[^a-z]", "", word.lower())
    text = re.sub(r"([b-df-hj-np-tv-z])\1+", r"\1", text)           # double consonants sound like one
    out, i = [], 0
    while i < len(text):
        found = next((m, sound) for pattern, sound in _RULES if (m := pattern.match(text, i)))
        out += found[1]
        i = found[0].end()
    return tuple(p for k, p in enumerate(out) if not (p == "HH" and (k + 1 == len(out) or out[k + 1] not in VOWELS)))       # a silent h


@lru_cache(maxsize=20000)
def spoken(word):
    """Pronunciations of one word as tuples of sounds."""
    known = _known().get(word.lower())
    if known:
        return known
    ways = [by_rule(word)]                                          # Phule with an f or a p, Chougle like "shoe" or like "how"
    return ways + [by_rule(word.lower().replace(a, b)) for a, b in (("ph", "p"), ("ou", "au")) if a in word.lower()]


def pieces(name):
    """The ways to cut a name into syllable groups, as arcs (from, to, sounds). One group is one beat for the network.

    "Huzaifa" gives Hu, Huz, Huzai, Huzaif, Huzaifa, zai, zaif, zaifa, fa: a group may already show the next consonant,
    also the first one of the next word. name: tuple of sounds, with "|" between two words.
    """
    out, done, words = [], 0, []
    for sound in name:
        if sound == "|" or not words:
            words.append([])
        if sound != "|":
            words[-1].append(sound)
    for w, phones in enumerate(words):
        vowels = [i for i, p in enumerate(phones) if p in VOWELS]
        cuts = [0]
        for a, b in zip(vowels, vowels[1:]):
            together = b - a > 2 and phones[b - 1] in ("R", "L", "Y", "W", "v") and phones[b - 2] not in ("R", "L", "N", "M", "NG")
            cuts.append(b if b - a == 1 else b - 2 if together else b - 1)
        cuts.append(len(phones))
        following = phones + words[w + 1][:1] if w + 1 < len(words) else phones
        for i in range(len(cuts) - 1):
            for j in range(i + 1, min(len(cuts), i + 5)):
                out.append((done + i, done + j, tuple(phones[cuts[i]:cuts[j]])))
                if cuts[j] < len(following) and following[cuts[j]] not in VOWELS:
                    out.append((done + i, done + j, tuple(following[cuts[i]:cuts[j] + 1])))
        done += len(cuts) - 1
    return done, out


_ALIKE = {s: group.split()[0] for group in ("S Z", "F V v W", "T TH DH D th", "K G", "CH JH SH ZH", "P B", "u UH UW OW AO AW OY au", "e EH EY AE AY ai", "a AA AH",
                                             "IH IY") for s in group.split()}


def looks(phones):
    """What is left of the sounds on the lips. Two names with the same result cannot be told apart in a video."""
    return tuple(_ALIKE.get(p, p) for p in phones if p not in ("HH", "|"))
