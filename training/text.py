"""Everything about text: reading targets, letters <-> numbers, decoding and error rates."""

VOCAB = " abcdefghijklmnopqrstuvwxyz"       # index 0 is the CTC blank, so add 1
SLOTS = ["command", "color", "preposition", "letter", "digit", "adverb"]

# A GRID file name is the sentence in short form: bbaf2n = "bin blue at f two now"
_COMMAND = {"b": "bin", "l": "lay", "p": "place", "s": "set"}
_COLOR = {"b": "blue", "g": "green", "r": "red", "w": "white"}
_PREP = {"a": "at", "b": "by", "i": "in", "w": "with"}
_DIGIT = dict(zip("z123456789", "zero one two three four five six seven eight nine".split()))
_ADVERB = {"a": "again", "n": "now", "p": "please", "s": "soon"}


def read_align(path):
    """GRID alignment lines are 'start end word'. Drop the silences and keep the sentence."""
    with open(path) as f:
        words = [line.split()[2] for line in f if line.strip()]
    return " ".join(w for w in words if w not in ("sil", "sp"))


def sentence_from_name(name):
    """'bbaf2n' -> 'bin blue at f two now'. Returns None if it is not a GRID name."""
    n = name.lower()
    if len(n) != 6 or not ("a" <= n[3] <= "z"):
        return None
    try:
        return " ".join([_COMMAND[n[0]], _COLOR[n[1]], _PREP[n[2]], n[3], _DIGIT[n[4]], _ADVERB[n[5]]])
    except KeyError:
        return None


def encode(sentence):
    return [VOCAB.index(c) + 1 for c in sentence]


def greedy(logp):
    """logp: (frames, 28). Take the best letter per frame, merge repeats, then drop blanks."""
    out, prev = [], 0
    for i in logp.argmax(-1).tolist():
        if i != prev and i != 0:
            out.append(VOCAB[i - 1])
        prev = i
    return "".join(out)


def edit_distance(a, b):
    """How many inserts, deletes or swaps turn sequence a into sequence b."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diag, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diag, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diag + (x != y))
    return row[-1]


def cer(truths, preds):
    """Character error rate: wrong letters / total letters, over the whole set."""
    return sum(edit_distance(t, p) for t, p in zip(truths, preds)) / sum(len(t) for t in truths)


def wer(truths, preds):
    """Word error rate: wrong words / total words, over the whole set."""
    pairs = [(t.split(), p.split()) for t, p in zip(truths, preds)]
    return sum(edit_distance(t, p) for t, p in pairs) / sum(len(t) for t, _ in pairs)
