"""Finds the names whose sounds fit the lips, beat by beat.

The CTC layer marks a syllable or a short word at one moment and stays blank in between. A name is therefore laid
over the clip as a chain of beats, in every way it can be cut, and the best fit counts.
"""
import numpy as np

from pipeline.sounds import pieces

NEVER = -1e10
CREDIT = 10.0                   # every beat is one of thousands of possible ones, so unlikely by itself. Chosen on 118 long words in place of names
WORD = 4.0                      # the same for a word piece of the network. It fits its own pieces better, so they need less
WINDOW = 90                     # a name takes at most this many pictures (3.6 seconds)


def forward(ctc, ids, credit=0.0, start=None):
    """out[t]: log-probability of the best way to say exactly these word pieces in the pictures before t."""
    blank, done = ctc[:, 0], start
    if done is None:
        done = np.concatenate([[0.0], np.cumsum(blank)])
    for i in ids:
        on, after = np.full((2, len(ctc) + 1), NEVER)
        for t in range(1, len(ctc) + 1):
            on[t] = max(on[t - 1], done[t - 1] + credit) + ctc[t - 1, i]
            after[t] = max(after[t - 1], on[t - 1]) + blank[t - 1]
        done = np.maximum(on, after)
    return done


def backward(ctc, ids):
    """rest[t]: log-probability that these word pieces are said in the pictures from t on, and nothing else."""
    return forward(ctc[::-1], ids[::-1])[::-1]


class NameTable:
    """All ways to cut a list of names into beats. names: {name: [pronunciation, ...]}"""

    def __init__(self, names):
        self.names, self.pieces = list(names), {}
        source, target, piece, first, last, owner, node = [], [], [], [], [], [], 0
        for n, ways in enumerate(names.values()):
            for sounds in ways:
                count, arcs = pieces(sounds)
                for a, b, p in arcs:
                    source.append(node + a)
                    target.append(node + b)
                    piece.append(self.pieces.setdefault(p, len(self.pieces)))
                first.append(node)
                last.append(node + count)
                owner.append(n)
                node += count + 1
        order = np.argsort(target, kind="stable")
        self.source, self.target, self.piece = (np.array(x)[order] for x in (source, target, piece))
        self.nodes, self.first, self.last, self.owner = node, np.array(first), np.array(last), np.array(owner)
        self.goals, self.starts = np.unique(self.target, return_index=True)

    def look(self, units, seen):
        """How well every beat fits every picture."""
        return units.look(seen, units.rows(list(self.pieces)))

    def ends(self, fit, blank, start):
        """(names, pictures + 1): log-probability that the name is finished right before each picture."""
        frames = len(blank)
        likely = np.flatnonzero(start > start.max() - 12)
        on, idle = np.full(len(self.piece), NEVER), np.full(self.nodes, NEVER)
        out = np.full((len(self.names), frames + 1), NEVER)
        for t in range(likely[0], min(frames, likely[-1] + WINDOW)):
            reach = idle.copy()
            reach[self.goals] = np.maximum(reach[self.goals], np.maximum.reduceat(on, self.starts))
            reach[self.first] = start[t]
            on = np.maximum(on, reach[self.source] + CREDIT) + fit[self.piece, t]
            idle = reach + blank[t]
            now = np.full(self.nodes, NEVER)
            now[self.goals] = np.maximum.reduceat(on, self.starts)
            np.maximum.at(out[:, t + 1], self.owner, now[self.last])
        return out
