"""Turns the networks' output into words: beam search, combining both models, command mode and word timing.

Only scores that come from the picture are used. There is no language model that could fill in missing words.
"""
from functools import lru_cache

import numpy as np
import sentencepiece as spm

import config
from models.visual_speech_model import AVSR_EOS, AVSR_TOKENS, FLARE_EOS, FLARE_TOKENS

NEVER = -1e10
add = np.logaddexp
_AVSR_ID = {t: i for i, t in enumerate(AVSR_TOKENS)}
_FLARE_ID = {t: i for i, t in enumerate(FLARE_TOKENS)}

# The fixed grammar of the GRID corpus: 51 words, always in this order
GRID = [["bin", "lay", "place", "set"], ["blue", "green", "red", "white"], ["at", "by", "in", "with"],
        list("abcdefghijklmnopqrstuvxyz"),
        ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"],
        ["again", "now", "please", "soon"]]


@lru_cache
def _spm(name):
    return spm.SentencePieceProcessor(model_file=str(config.ASSETS / name))


def avsr_ids(sentence):
    return [_AVSR_ID.get(p, 1) for p in _spm("autoavsr_spm.model").encode(sentence.upper(), out_type=str)]


def flare_ids(sentence):
    return [_FLARE_ID.get(p, 3) for p in _spm("flare_spm.model").encode(sentence.lower(), out_type=str)]


def _words(ids, tokens, special):
    return " ".join("".join(tokens[i] for i in ids if i not in special).replace("▁", " ").split()).lower()


class CtcPrefix:
    """Exact probability that the clip starts with a given text, summed over every possible timing."""

    def __init__(self, logp):
        self.x, self.frames = logp, len(logp)

    def start(self):
        r = np.full((self.frames, 2), NEVER)
        r[:, 1] = np.cumsum(self.x[:, 0])
        return r, 0.0

    def extend(self, length, last, tokens, r_prev):
        x, n = self.x, len(tokens)
        emit = x[:, tokens]
        r = np.full((self.frames, 2, n), NEVER)
        if length == 0:
            r[0, 0] = emit[0]
        total = add(r_prev[:, 0], r_prev[:, 1])
        before = np.repeat(total[:, None], n, 1)
        if length:
            before[:, tokens == last] = r_prev[:, 1:2]          # the same letter twice needs a blank between
        first = max(length, 1)
        score = r[first - 1, 0].copy()
        for t in range(first, self.frames):
            r[t, 0] = add(r[t - 1, 0], before[t - 1]) + emit[t]
            r[t, 1] = add(r[t - 1, 0], r[t - 1, 1]) + x[t, 0]
            score = add(score, before[t - 1] + emit[t])
        score[tokens == AVSR_EOS] = total[-1]
        score[tokens == 0] = NEVER
        return score, r


def beam_avsr(models, enc, beam=8, look=16):
    """Auto-AVSR's published search: 0.9 x decoder + 0.1 x CTC."""
    ctc = [CtcPrefix(c) for c in enc["ctc"]]
    w, frames = config.CTC_WEIGHT, len(enc["ctc"][0])
    alive, done = [([AVSR_EOS], 0.0, [c.start() for c in ctc])], []
    for _ in range(int(frames * 0.7) + 4):
        logp = models.next_avsr(np.array([a[0] for a in alive], np.int64), enc["avsr"]) * (1 - w)
        options = []
        for i, (seq, score, states) in enumerate(alive):
            tokens = np.argpartition(-logp[i], look)[:look]
            if AVSR_EOS not in tokens:
                tokens = np.append(tokens, AVSR_EOS)
            total, new = score + logp[i][tokens], []
            for c, (r, old) in zip(ctc, states):
                psi, r_new = c.extend(len(seq) - 1, seq[-1], tokens, r)
                total = total + w * (psi - old) / len(ctc)
                new.append((r_new, psi))
            options += [(float(total[j]), i, int(k), j, new) for j, k in enumerate(tokens)]
        options.sort(key=lambda o: -o[0])
        nxt = []
        for score, i, k, j, new in options[:beam]:
            seq = alive[i][0] + [k]
            if k == AVSR_EOS:
                done.append((_words(seq, AVSR_TOKENS, {0, AVSR_EOS}), score))
            else:
                nxt.append((seq, score, [(r[:, :, j], psi[j]) for r, psi in new]))
        alive = nxt
        best_done = max((s for _, s in done), default=NEVER)
        if not alive or (best_done > alive[0][1] and (len(done) >= 3 or best_done > alive[0][1] + 8)):
            break
    return _best_of(done)


def beam_flare(models, enc, beam=8):
    frames = enc["flare"][0].shape[1]
    alive, done = [([FLARE_EOS], 0.0)], []
    for _ in range(min(frames, 200)):
        logp = models.next_flare(np.array([a[0] for a in alive], np.int64), enc["flare"])
        total = np.array([a[1] for a in alive])[:, None] + logp
        nxt = []
        for flat in np.argsort(-total, axis=None)[:2 * beam]:
            i, k = divmod(int(flat), logp.shape[1])
            seq, score = alive[i][0] + [k], float(total[i, k])
            if k == FLARE_EOS:
                done.append((_words(seq, FLARE_TOKENS, {0, 1, 2, 3}), score, score / (len(seq) - 1)))
            elif len(nxt) < beam:
                nxt.append((seq, score))
        alive = nxt
        if len(done) >= beam or not alive:
            break
    done.sort(key=lambda d: -d[2])
    return _best_of([(text, score) for text, score, _ in done], keep_order=True)


def _best_of(found, keep_order=False):
    seen, out = set(), []
    for text, score in found if keep_order else sorted(found, key=lambda f: -f[1]):
        if text and text not in seen:
            seen.add(text)
            out.append((text, score))
    return out


def score_texts(step, sequences, start, end):
    """Log-probability a decoder gives to each finished sentence. Shared beginnings are computed once."""
    full = [[start] + s + [end] for s in sequences]
    logp = [[] for _ in full]
    for n in range(1, max(map(len, full))):
        same = {}
        for i, s in enumerate(full):
            if len(s) > n:
                same.setdefault(tuple(s[:n]), []).append(i)
        out = step(np.array(list(same), np.int64))
        for row, members in zip(out, same.values()):
            for i in members:
                logp[i].append(float(row[full[i][n]]))
    return logp


def ctc_score(logp, ids):
    """Log-probability of a full text under CTC."""
    path = np.zeros(2 * len(ids) + 1, int)
    path[1::2] = ids
    a = np.full(len(path), NEVER)
    a[0] = logp[0, 0]
    if ids:
        a[1] = logp[0, path[1]]
    skip = np.zeros(len(path), bool)
    skip[2:] = (path[2:] != 0) & (path[2:] != path[:-2])
    for t in range(1, len(logp)):
        b = a.copy()
        b[1:] = add(b[1:], a[:-1])
        b[2:] = np.where(skip[2:], add(b[2:], a[:-2]), b[2:])
        a = b + logp[t, path]
    return float(add(a[-1], a[-2])) if len(a) > 1 else float(a[-1])


def read(models, enc, beam=8):
    """Free reading. Returns candidates [{text, score, avsr, flare}] best first, and each model's own favorite.

    With both models, each one proposes sentences and then judges the other one's proposals.
    """
    own = beam_avsr(models, enc, beam)
    if models.engine == "fast" or not own:
        return [{"text": t, "score": s, "avsr": s, "flare": None} for t, s in own], {"Auto-AVSR": own[0][0] if own else ""}
    other = beam_flare(models, enc, beam)
    texts = list(dict.fromkeys([t for t, _ in own[:beam]] + [t for t, _ in other[:beam]]))
    a_known, f_known = dict(own), dict(other)
    new_a, new_f = [t for t in texts if t not in a_known], [t for t in texts if t not in f_known]
    if new_a:
        ids = [avsr_ids(t) for t in new_a]
        dec = score_texts(lambda y: models.next_avsr(y, enc["avsr"]), ids, AVSR_EOS, AVSR_EOS)
        for t, i, d in zip(new_a, ids, dec):
            ctc = np.mean([ctc_score(c, i) for c in enc["ctc"]])
            a_known[t] = (1 - config.CTC_WEIGHT) * sum(d) + config.CTC_WEIGHT * ctc
    if new_f:
        dec = score_texts(lambda y: models.next_flare(y, enc["flare"]), [flare_ids(t) for t in new_f], FLARE_EOS, FLARE_EOS)
        f_known.update({t: sum(d) for t, d in zip(new_f, dec)})
    w = config.FLARE_WEIGHT
    out = [{"text": t, "score": (1 - w) * a_known[t] + w * f_known[t], "avsr": a_known[t], "flare": f_known[t]} for t in texts]
    out.sort(key=lambda c: -c["score"])
    return out, {"Auto-AVSR": own[0][0], "FLARE Large": other[0][0] if other else ""}


def read_commands(models, enc, grammar=GRID, beam=12):
    """Command mode: only sentences of a fixed grammar are allowed, so far fewer mistakes are possible."""
    kept = [("", 0.0)]
    for i, words in enumerate(grammar):
        texts = [f"{t} {w}".strip() for t, _ in kept for w in words]
        ids = [avsr_ids(t) for t in texts]
        dec = score_texts(lambda y: models.next_avsr(y, enc["avsr"]), ids, AVSR_EOS, AVSR_EOS)
        final = i == len(grammar) - 1
        scores = [sum(d) if final else sum(d[:-1]) for d in dec]
        if final:
            scores = [0.7 * s + 0.3 * np.mean([ctc_score(c, k) for c in enc["ctc"]]) for s, k in zip(scores, ids)]
        order = np.argsort(scores)[::-1][:beam]
        kept = [(texts[k], float(scores[k])) for k in order]
    return ([{"text": t, "score": s, "avsr": s, "flare": None} for t, s in kept], {"Auto-AVSR": kept[0][0]})


def word_times(enc, sentence):
    """When each word was on the lips: the best path of the final text through the CTC output.

    Returns [(start frame, end frame, evidence)], evidence being the average log-probability on that path.
    """
    ids = avsr_ids(sentence)
    logp = np.mean(enc["ctc"], 0)
    path = np.zeros(2 * len(ids) + 1, int)
    path[1::2] = ids
    n, frames = len(path), len(logp)
    best, back = np.full(n, NEVER), np.zeros((frames, n), int)
    best[0], best[1] = logp[0, 0], logp[0, path[1]]
    for t in range(1, frames):
        steps = np.stack([best, np.r_[NEVER, best[:-1]], np.r_[NEVER, NEVER, best[:-2]]])
        steps[2, path == 0] = NEVER
        steps[2, 2:][path[2:] == path[:-2]] = NEVER
        back[t] = steps.argmax(0)
        best = steps.max(0) + logp[t, path]
    s = n - 1 if best[-1] > best[-2] else n - 2
    seat = np.zeros(frames, int)
    for t in range(frames - 1, -1, -1):
        seat[t] = s
        s -= back[t, s]
    spans = []                                              # one entry per token: (first frame, last frame, evidence)
    for k in range(len(ids)):
        at = np.flatnonzero(seat == 2 * k + 1)
        spans.append((at[0], at[-1], float(logp[at, ids[k]].max())) if len(at) else None)
    out, piece = [], []
    for k, i in enumerate(ids):
        if AVSR_TOKENS[i].startswith("▁") and piece:
            out.append(piece)
            piece = []
        piece.append(spans[k])
    out.append(piece)
    out = [[p for p in w if p] for w in out]
    words = sentence.split()
    if len(out) != len(words) or not all(out):              # should not happen; spread the words evenly instead
        edges = np.linspace(0, frames, len(words) + 1)
        return [(edges[i], edges[i + 1], None) for i in range(len(words))]
    peaks = [(w[0][0], w[-1][1], float(np.mean([p[2] for p in w]))) for w in out]
    times = []
    for i, (a, b, e) in enumerate(peaks):                   # CTC marks a word near its middle: widen to the neighbors
        left = max((peaks[i - 1][1] + a) / 2 if i else a - 5, a - 6)
        right = min((b + peaks[i + 1][0]) / 2 if i + 1 < len(peaks) else b + 5, b + 6)
        times.append((max(0, left), min(frames, max(right, left + 1)), e))
    return times
