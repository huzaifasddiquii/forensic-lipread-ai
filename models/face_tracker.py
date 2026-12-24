"""Follows each face through the video, so two people are never mixed into one transcript.

A track ends when the camera cuts to another shot or when the face is gone for more than half a second.
Tracks from different shots are only grouped by what the picture around the head looks like (background and
clothes colors). The app never compares faces to work out who somebody is.
"""
import cv2
import numpy as np

import config

MAX_GAP = config.FPS // 2


def overlap(a, b):
    """Intersection over union of two [x, y, w, h] boxes."""
    x = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    y = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = x * y
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


class Track:
    def __init__(self, shot, t, box):
        self.shot, self.start, self.last, self.box = shot, t, t, np.asarray(box[:4], float)
        self.frames = {}        # frame number -> what the mouth extractor measured
        self.looks = []         # color histograms of the area around the head

    @property
    def seconds(self):
        return (self.last - self.start + 1) / config.FPS


class ShotDetector:
    """True when the picture changes so much that it must be a camera cut."""

    def __init__(self):
        self.prev_small = self.prev_hist = None

    def __call__(self, frame):
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        hist = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [8, 4, 4],
                            [0, 180, 0, 256, 0, 256]).ravel()
        hist /= hist.sum()
        cut = False
        if self.prev_small is not None:
            moved = np.abs(small.astype(int) - self.prev_small).mean()
            differs = 0.5 * np.abs(hist - self.prev_hist).sum()
            cut = (moved > 28 and differs > 0.35) or moved > 60
        self.prev_small, self.prev_hist = small.astype(int), hist
        return cut


class FaceTracker:
    def __init__(self):
        self.active, self.done, self.shot = [], [], 0

    def cut(self):
        self.done += self.active
        self.active, self.shot = [], self.shot + 1

    def update(self, t, boxes):
        """Give each detected face to the track it fits best. Unclaimed faces start new tracks."""
        pairs = sorted(((self._fit(tr, b), i, j) for i, tr in enumerate(self.active) for j, b in enumerate(boxes)),
                       reverse=True)
        used_t, used_b = set(), set()
        for fit, i, j in pairs:
            if fit < 0.25 or i in used_t or j in used_b:
                continue
            used_t.add(i)
            used_b.add(j)
            self.active[i].box, self.active[i].last = np.asarray(boxes[j][:4], float), t
        for j, b in enumerate(boxes):
            if j not in used_b and len(self.active) < config.MAX_PEOPLE * 2:
                self.active.append(Track(self.shot, t, b))
        self.expire(t)

    @staticmethod
    def _fit(track, box):
        """Overlap, or closeness when a head moved fast between two looks."""
        a, b = track.box, box[:4]
        gap = np.hypot(a[0] + a[2] / 2 - b[0] - b[2] / 2, a[1] + a[3] / 2 - b[1] - b[3] / 2) / max(a[3], b[3])
        same_size = min(a[3], b[3]) / max(a[3], b[3])
        return max(overlap(a, b), (1 - gap) * same_size if gap < 0.6 and same_size > 0.6 else 0)

    def expire(self, t):
        gone = [tr for tr in self.active if t - tr.last > MAX_GAP]
        self.done += gone
        self.active = [tr for tr in self.active if t - tr.last <= MAX_GAP]

    def finish(self):
        self.done += self.active
        self.active = []
        return self.done


def surroundings(frame, box):
    """Color histogram of the area around the head: background and clothes, not the face."""
    h, w = frame.shape[:2]
    x, y, bw, bh = box
    x0, x1 = int(max(0, x - bw)), int(min(w, x + 2 * bw))
    y0, y1 = int(max(0, y - bh * 0.4)), int(min(h, y + 2.4 * bh))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    area = cv2.cvtColor(cv2.resize(frame[y0:y1, x0:x1], (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    fx0, fx1 = int((x - x0) / (x1 - x0) * 64), int((x + bw - x0) / (x1 - x0) * 64)
    fy0, fy1 = int((y - y0) / (y1 - y0) * 64), int((y + bh - y0) / (y1 - y0) * 64)
    mask = np.full((64, 64), 255, np.uint8)
    mask[max(0, fy0):max(0, fy1), max(0, fx0):max(0, fx1)] = 0
    hist = cv2.calcHist([area], [0, 1, 2], mask, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return hist / max(hist.sum(), 1)


def group_tracks(tracks, threshold=0.45):
    """Suggest which tracks from different shots show the same person. Returns a list of lists.

    Two faces on screen at the same time are always two people.
    """
    groups = []
    for tr in sorted(tracks, key=lambda t: t.start):
        look = np.mean(tr.looks, 0) if tr.looks else None
        best, best_score = None, threshold
        for g in groups:
            if any(tr.start <= o.last and o.start <= tr.last for o in g):
                continue
            for o in g:
                if o.shot == tr.shot:       # same shot: it must be at the same place to be the same person
                    near = overlap(o.box, tr.box) > 0.3
                    score = 1.0 if near else 0.0
                else:
                    score = float(np.minimum(look, np.mean(o.looks, 0)).sum()) if look is not None and o.looks else 0
                if score > best_score:
                    best, best_score = g, score
        if best is None:
            groups.append([tr])
        else:
            best.append(tr)
    return groups
