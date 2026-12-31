"""New output units for the CTC layer of Auto-AVSR, made from sounds.

The network can only write 5,049 English word pieces. Each piece is one row of weights in its last layer. A small
network, trained on these rows (training/sound_units.py), learned how the sounds of a piece decide its weights. So it
can make a new row for sounds that are no English piece, such as "huzaif", and the lips can be compared with it.
"""
import numpy as np

import config
from pipeline.sounds import GROUPS, PHONES

_VOICE = dict(zip("S Z F V T D K G CH JH SH ZH P B".split(), "Z S V F D T G K JH CH ZH SH B P".split()))
CHOICES = [(k, start) for k in range(3) for start in (0, 1)]
FIRST, LAST = 6, 5              # so many sounds from the start and from the end are described by their place
_ID = {p: i + 1 for i, p in enumerate(PHONES)}
_ALIKE = np.zeros(len(PHONES) + 1, int)                 # sounds that look alike on the lips share a second number
for _n, _group in enumerate(("P B M", "F V", "TH DH", "T D N L S Z", "CH JH SH ZH", "K G NG HH Y", "R", "W", "IY IH", "EH EY AE", "AA AH AY",
                             "AO OW OY", "UH UW", "AW", "ER")):
    for _p in _group.split():
        _ALIKE[_ID[_p]] = _n + 1
_KINDS = _ALIKE.max() + 1
SIZE = (FIRST + LAST) * (len(_ALIKE) + _KINDS) + len(_ALIKE) + _KINDS * _KINDS + 2


def _version(sound, k):
    """Version k of a sound: 0 as it is, 1 with the other voice, 2 as it is with another vowel of its group."""
    if sound in GROUPS:
        return _ID[GROUPS[sound][k % len(GROUPS[sound])]]
    return _ID[_VOICE.get(sound, sound) if k == 1 else sound]


def describe(pieces, word_start):
    """Numbers that describe a list of pieces (tuples of sound numbers): sounds by place, sounds at all, neighbors, length."""
    n, longest = len(pieces), max(map(len, pieces))
    x = np.zeros((n, longest), int)
    for i, p in enumerate(pieces):
        x[i, :len(p)] = p
    size, look, row = np.array([len(p) for p in pieces]), _ALIKE[x], np.arange(n)
    out, at = np.zeros((n, SIZE), np.float32), 0
    for values, width in ((x, len(_ALIKE)), (look, _KINDS)):
        for i in range(FIRST):
            if i < longest:
                out[row, at + values[:, i]] = values[:, i] > 0
            at += width
        for i in range(LAST):
            there = size > i
            out[row[there], at + values[there, size[there] - 1 - i]] = 1
            at += width
    for i in range(longest):
        there = x[:, i] > 0
        out[row[there], at + x[there, i]] += 1
        if i + 1 < longest:
            there = x[:, i + 1] > 0
            out[row[there], at + len(_ALIKE) + look[there, i] * _KINDS + look[there, i + 1]] += 1
    out[:, -2], out[:, -1] = size / 8, word_start
    return out


def _bend(x):
    """GELU, the bend between the layers of the small network."""
    return 0.5 * x * (1 + np.tanh(0.7978846 * (x + 0.044715 * x * x * x)))


class SoundUnits:
    def __init__(self, path=None):
        saved = np.load(path or config.ASSETS / "sound_units.npz")
        self.w = {k: saved[k].astype(np.float32) for k in saved.files}                          # two networks, one after the other
        for k in ("a0", "b0", "row0", "start0"):
            self.w[k] = self.w[k][:, None]
        self.known, self.made = {}, np.zeros((0, self.w["row"].shape[2] + 1), np.float32)       # rows that were made before

    def rows(self, pieces):
        """New rows for the CTC layer, and their starting values. pieces: tuples of sounds.

        Lips do not show the voice (s or z, f or v), and a group such as "a" stands for several sounds. So every piece is made
        in several versions that look the same, once as the beginning of a word and once as its middle, and these are averaged.
        So are the two networks: they make different mistakes.
        """
        new = [p for p in dict.fromkeys(pieces) if p not in self.known]
        if new:
            w, total = self.w, 0
            for k, start in CHOICES:
                x = describe([tuple(_version(s, k) for s in p) for p in new], start)
                x = _bend(_bend(x @ w["a"] + w["a0"]) @ w["b"] + w["b0"])
                total = total + np.concatenate([x @ w["row"] + w["row0"], x @ w["start"] + w["start0"]], 2).mean(0)
            self.known.update({p: len(self.known) + i for i, p in enumerate(new)})
            self.made = np.vstack([self.made, total / len(CHOICES)])
        return self.made[[self.known[p] for p in pieces]]

    def look(self, seen, rows):
        """Log-probability of every new unit in every picture, (units, pictures), averaged over both views."""
        found = []
        for memory, ctc in zip(seen["memory"], seen["ctc"]):
            h = memory[0].astype(np.float32)
            # the network gives only finished log-probabilities. The blank tells what was subtracted in each picture
            norm = h @ self.w["blank"] + self.w["blank0"] - ctc[:, 0].astype(np.float32)
            found.append(rows[:, :-1] @ h.T + rows[:, -1:] - norm)
        return np.logaddexp.reduce(found) - np.log(len(found))
