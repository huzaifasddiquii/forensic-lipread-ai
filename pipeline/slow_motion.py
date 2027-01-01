"""Slow motion for fast speech.

The networks learned from talks with about 4.6 syllables per second. When somebody speaks much faster, a syllable gets only
one or two pictures and the networks skip words. So a stretch that is fast or hard to read is stretched and read again, and
the reading counts of which the networks are surer. The pictures in between are made by following every point of the mouth
from one picture to the next (optical flow). No sound and no guess about words is involved.
"""
import re

import cv2
import numpy as np

import config

STEPS = (1.5, 2.0)              # so many times slower. The second step only if the first one is still too fast
FAST = 5.5                      # syllables per second from which slow motion is tried
UNSURE = -0.8                   # and below this certainty, because very fast speech loses words and then looks slow


def syllables(text):
    return sum(max(1, len(re.findall("[aeiouy]+", w))) for w in text.split())


def certainty(candidates, ctc):
    """How sure the networks are of their best sentence, 0 is perfect. ctc: what the CTC layer says in every view."""
    if not candidates:
        return -np.inf
    view = np.logaddexp.reduce(ctc) - np.log(len(ctc))
    peaks = view.max(1)[view.argmax(1) > 0]
    return candidates[0]["score"] / max(1, syllables(candidates[0]["text"])) + (float(peaks.mean()) if len(peaks) else -1.0)


def next_step(now, candidates, certain, pictures):
    """The slow motion to try next, or None. now: how many times slower this reading was. pictures: how many it had."""
    if not candidates:
        return None
    fast = syllables(candidates[0]["text"]) / max(1, pictures) * config.FPS > FAST
    if now == 1:
        return STEPS[0] if fast or certain < UNSURE else None
    return STEPS[1] if now == STEPS[0] and fast else None


def slowed(pictures, times):
    """The same pictures (frames, height, width), shown so many times slower."""
    n, (h, w) = len(pictures), pictures.shape[1:]
    flow, (y, x) = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM), np.mgrid[:h, :w].astype(np.float32)
    big = [cv2.resize(p, (2 * w, 2 * h), interpolation=cv2.INTER_CUBIC) for p in pictures]          # finer movement can be followed
    out, done = [], None
    for moment in np.arange(0, n - 1 + 1e-6, 1 / times):
        i = min(int(moment), n - 2)
        m = np.float32(moment - i)
        if done != i:
            there, back = (cv2.resize(flow.calc(a, b, None), (w, h)) / 2 for a, b in ((big[i], big[i + 1]), (big[i + 1], big[i])))
            done = i
        before = cv2.remap(pictures[i], x - m * there[..., 0], y - m * there[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        after = cv2.remap(pictures[i + 1], x - (1 - m) * back[..., 0], y - (1 - m) * back[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append(cv2.addWeighted(before, 1 - float(m), after, float(m), 0))
    return np.stack(out)
