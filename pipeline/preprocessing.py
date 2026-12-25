"""First pass over a video: find faces, follow them, measure every mouth. Nothing is read yet."""
from dataclasses import dataclass, field

import cv2
import numpy as np

import config
from models.face_detector import FaceDetector
from models.face_tracker import FaceTracker, ShotDetector, group_tracks, surroundings
from models.mouth_extractor import MouthExtractor
from pipeline import video_loader
from utils.logging_config import get_logger
from utils.stored import PictureStore

log = get_logger("lipread.scan")


@dataclass
class Person:
    """One person in one clip: one or more tracks that belong together."""
    id: str
    tracks: list
    thumb: bytes = b""
    grouped: bool = False           # True when tracks from different shots were joined automatically

    @property
    def seconds(self):
        return sum(len(t.frames) for t in self.tracks) / config.FPS


@dataclass
class Scan:
    frames: int
    width: int
    height: int
    shots: int
    people: list = field(default_factory=list)
    turned: int = 0                 # degrees the video was turned for the analysis

    @property
    def duration(self):
        return self.frames / config.FPS


@dataclass
class View:
    """How the video has to be looked at."""
    turn: int = 0                   # degrees clockwise that bring the picture upright
    side: int = config.MAX_SIDE     # longest side of the pictures that are used
    search: int = 800               # size at which faces are searched


def choose_view(path):
    """Look at a few pictures: does the video lie on its side, and is the face so small that every pixel is needed?"""
    pictures = video_loader.samples(path, 4)
    view = View()
    if not pictures:
        return view
    turns = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    longest, detector = max(pictures[0].shape[:2]), FaceDetector()
    with MouthExtractor() as mouths:
        for view.search in (800, 1600, 3200):                   # faces far away show up only at a bigger size
            seen = {d: [detector.look(p if r is None else cv2.rotate(p, r), mouths, view.search) for p in pictures] for d, r in turns.items()}
            upright = {d: sum(u for u, _ in s) / len(s) for d, s in seen.items()}
            best = max(upright, key=upright.get)
            if upright[best] > 0.2 or longest <= view.search:
                break
    if upright[best] > 0.25 and upright[best] > 1.5 * upright[0]:       # only turn when it is clearly better
        view.turn = best
    if upright[best] <= 0.2:
        view.search = 800
    widths = [m for _, m in seen[view.turn] if m]
    if widths and longest > config.MAX_SIDE and np.median(widths) * config.MAX_SIDE / longest < 2 * config.GOOD_MOUTH_PX:
        view.side = min(config.ZOOM_SIDE, longest)
    return view


def scan_clip(path, progress=lambda share, text: None, expected_frames=None, preview=None, store=None, view=None):
    """preview: also write a small silent copy there. store: keep the face pictures in this file instead of in memory."""
    view = view or choose_view(path)
    detector, tracker, cut = FaceDetector(work_side=view.search), FaceTracker(), ShotDetector()
    n = w = h = 0
    store = PictureStore(store) if store else None
    with MouthExtractor() as mouths:
        for t, frame in video_loader.frames(path, preview, turn=view.turn, side=view.side):
            h, w = frame.shape[:2]
            if cut(frame):
                tracker.cut()
            lost = any(t - tr.last > 1 for tr in tracker.active)
            if t % config.DETECT_EVERY == 0 or lost or not tracker.active:
                tracker.update(t, detector(frame))
            for tr in tracker.active:
                m = mouths.measure(frame, tr.box)
                if m is None or _strayed(m["box"], tr.box):
                    continue
                if store:
                    m["patch"] = store.add(m["patch"].tobytes())
                tr.frames[t], tr.last = m, t
                tr.box = 0.5 * tr.box + 0.5 * _like_detector(m["box"])      # follow the head between looks
                if len(tr.looks) < 8 and t % 5 == 0:
                    look = surroundings(frame, tr.box)
                    if look is not None:
                        tr.looks.append(look)
            _drop_doubles(tracker)
            tracker.expire(t)
            n = t + 1
            if t % 10 == 0:
                progress(min(0.99, n / expected_frames) if expected_frames else 0.0, f"finding faces, {n / config.FPS:.0f} seconds done")
    if store:
        store.close()
    tracks = [tr for tr in tracker.finish() if len(tr.frames) >= config.MIN_TRACK_SECONDS * config.FPS]
    scan = Scan(n, w, h, tracker.shot + 1, _people(tracks), view.turn)
    log.info("scanned %d frames, %d shots, %d people", n, scan.shots, len(scan.people))
    return scan


def _like_detector(box):
    """The face points cover chin to forehead; the detector box is a little taller. Keep one style of box."""
    x, y, w, h = box
    return np.array([x - 0.02 * w, y - 0.08 * h, w * 1.04, h * 1.1])


def _strayed(found, box):
    """The point finder jumped to another face or object."""
    gap = np.hypot(found[0] + found[2] / 2 - box[0] - box[2] / 2, found[1] + found[3] / 2 - box[1] - box[3] / 2)
    return gap > 0.45 * box[3] or not 0.45 < found[3] / box[3] < 1.8


def _drop_doubles(tracker):
    """Two tracks on the same face: keep the older one."""
    from models.face_tracker import overlap
    keep = []
    for tr in sorted(tracker.active, key=lambda a: a.start):
        if all(overlap(tr.box, k.box) < 0.55 for k in keep):
            keep.append(tr)
    tracker.active = keep


def _people(tracks):
    groups = group_tracks(tracks)
    # people who are on screen longest and biggest come first; then number them from left to right
    size = lambda g: sum(len(t.frames) * np.median([m["box"][3] for m in t.frames.values()]) for t in g)    # noqa: E731
    groups = sorted(groups, key=size, reverse=True)[:config.MAX_PEOPLE]
    groups.sort(key=lambda g: (min(t.start for t in g) // config.FPS, np.median([t.box[0] for t in g])))
    return [Person(f"P{i + 1}", g, _thumbnail(g), len({t.shot for t in g}) > 1) for i, g in enumerate(groups)]


def _thumbnail(group):
    """The frame where the face is turned towards the camera and biggest."""
    best = max((m for t in group for m in t.frames.values()), key=lambda m: m["box"][3] * (1 - m["turn"] / 90))
    return best["patch"].tobytes()


def thumbnail_image(person):
    return cv2.imdecode(np.frombuffer(person.thumb, np.uint8), cv2.IMREAD_GRAYSCALE)
