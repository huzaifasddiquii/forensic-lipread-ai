"""Finds the lips on a tracked face and cuts the mouth out exactly the way the models were trained.

Auto-AVSR and FLARE both learned from faces that were turned upright, scaled to a standard face and cut to a
96 x 96 mouth picture. A different crop would still look fine to us, but the models would read much worse.
"""
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import config
from utils.downloads import path_of

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
NOSE = [98, 97, 2, 326, 327]
LIPS = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 78, 81, 13, 311, 308, 402, 14, 178]
OUTER_LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
INNER_LIPS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
CORNERS, INNER_GAP, OUTER_GAP, CHIN, FOREHEAD = (61, 291), (13, 14), (0, 17), 152, 10

_mean = np.load(config.ASSETS / "mean_face.npy")
STANDARD = np.stack([_mean[36:42].mean(0), _mean[42:48].mean(0), _mean[31:36].mean(0), _mean[48:68].mean(0)])

SMOOTH = 6                  # the face position is averaged over 6 frames on each side
PATCH_SCALE = 1.9           # the kept face picture is 1.9 x the height of the face


class MouthExtractor:
    """One per analysis: MediaPipe objects must not be shared between threads."""

    def __init__(self):
        self.net = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path_of("landmarks"))),
            running_mode=vision.RunningMode.IMAGE, num_faces=1, min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3))

    def close(self):
        self.net.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def measure(self, frame, box):
        """Look at one face. Returns None when no clear face points can be found."""
        x, y, w, h = box
        side = PATCH_SCALE * max(h, w * 1.15)
        ox, oy = x + w / 2 - side / 2, y + h / 2 + 0.09 * side - side / 2
        k = config.PATCH / side
        to_patch = np.array([[k, 0, -ox * k], [0, k, -oy * k]])
        patch = cv2.warpAffine(frame, to_patch, (config.PATCH, config.PATCH),
                               flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        found = self.net.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)))
        if not found.face_landmarks:
            return None
        raw = found.face_landmarks[0]
        pts = np.array([[p.x, p.y, p.z] for p in raw]) * config.PATCH
        full = pts[:, :2] / k + (ox, oy)                        # points in the coordinates of the video
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        return {
            "patch": cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 95])[1],     # keeps memory small
            "to_patch": to_patch,
            "keys": np.stack([full[i].mean(0) for i in (RIGHT_EYE, LEFT_EYE, NOSE, LIPS)]),
            "lips": full[OUTER_LIPS + INNER_LIPS].astype(np.float32),
            "box": _box_from(full),
            **_mouth_numbers(pts, full, gray),
        }


def _box_from(full):
    lo, hi = full.min(0), full.max(0)
    return np.array([lo[0], lo[1], *(hi - lo)])


def _mouth_numbers(pts, full, gray):
    dist = lambda a, b: float(np.linalg.norm(full[a] - full[b]))                        # noqa: E731
    face = np.linalg.norm(full[RIGHT_EYE + LEFT_EYE].mean(0) - full[LIPS].mean(0)) + 1e-6
    # how far the head is turned: depth difference between the two sides of the face
    side = pts[454] - pts[234]
    turn = abs(np.degrees(np.arctan2(side[2], np.hypot(side[0], side[1]))))
    m = pts[LIPS][:, :2]
    (x0, y0), (x1, y1) = np.maximum(m.min(0) - 6, 0).astype(int), (m.max(0) + 6).astype(int)
    mouth = gray[y0:y1, x0:x1]
    return {"width": dist(*CORNERS), "open": dist(*INNER_GAP) / face, "tall": dist(*OUTER_GAP) / face,
            "wide": dist(*CORNERS) / face, "turn": float(turn),
            "light": float(mouth.mean()) if mouth.size else 0.0}


def cut_mouths(measured, numbers):
    """measured: {frame: result of measure()}, numbers: the frames to cut (consecutive).

    Returns lips and faces as uint8 arrays (frames, 88, 88). Short gaps are filled from the frames around them.
    """
    seen = np.array(sorted(measured))
    keys = np.stack([measured[t]["keys"] for t in seen]).reshape(len(seen), 8)
    numbers = np.asarray(numbers)
    filled = np.stack([np.interp(numbers, seen, keys[:, j]) for j in range(8)], 1).reshape(-1, 4, 2)
    nearest = seen[np.abs(seen[None] - numbers[:, None]).argmin(1)]
    tilt = _tilt(np.median(filled, 0))
    lips, faces = np.empty((2, len(numbers), 88, 88), np.uint8)
    cache = {}
    for i in range(len(numbers)):
        m = min(SMOOTH, i, len(numbers) - 1 - i)
        k = filled[i - m:i + m + 1].mean(0)
        k = k + filled[i].mean(0) - k.mean(0)                   # smooth the shape, but stay on the face
        t = int(nearest[i])
        if t not in cache:
            cache = {t: cv2.imdecode(np.frombuffer(measured[t]["patch"].tobytes(), np.uint8), cv2.IMREAD_GRAYSCALE)}
        back = cv2.invertAffineTransform(measured[t]["to_patch"])
        lips[i] = _warp(cache[t], _lip_transform(k), back)[4:92, 4:92]
        faces[i] = _warp(cache[t], _face_transform(k, tilt), back)[4:92, 4:92]
    return lips, faces


def _warp(patch, transform, back):
    whole = np.vstack([transform, [0, 0, 1]]) @ np.vstack([back, [0, 0, 1]])
    shrink = np.sqrt(abs(np.linalg.det(whole[:2, :2])))
    if shrink < 0.6:                                            # blur first, so fine detail does not flicker
        patch = cv2.GaussianBlur(patch, (0, 0), 0.45 / shrink)
    return cv2.warpAffine(patch, whole[:2], (96, 96), flags=cv2.INTER_LINEAR)


def _lip_transform(keys):
    """Turn and scale the face onto the standard face, with the mouth in the middle of a 96 x 96 picture."""
    m, _ = cv2.estimateAffinePartial2D(keys.astype(np.float32), STANDARD.astype(np.float32), method=cv2.LMEDS)
    if m is None:
        k = 0.2615 * 256 / max(np.linalg.norm(keys[:2].mean(0) - keys[3]), 1)
        m = np.array([[k, 0, 0], [0, k, 0]], float)
    centre = m[:, :2] @ keys[3] + m[:, 2]
    m[:, 2] += 48 - np.round(centre)
    return m


def _tilt(keys):
    """Angle of a head that leans strongly to one side. Small angles are normal in the clips the model learned from."""
    eyes = keys[1] - keys[0]
    angle = np.arctan2(eyes[1], eyes[0])
    return angle if abs(angle) > np.radians(12) else 0.0


def _face_transform(keys, tilt=0.0):
    """The whole face the way it sits in LRS3 clips: eyes at 26% and mouth at 52% of the height."""
    if tilt:
        c, s, middle = np.cos(-tilt), np.sin(-tilt), keys.mean(0)
        turn = np.array([[c, -s], [s, c]])
        straight = _face_transform((keys - middle) @ turn.T + middle)
        whole = np.eye(3)
        whole[:2, :2], whole[:2, 2] = turn, middle - turn @ middle
        return straight @ whole
    eyes, mouth = keys[:2].mean(0), keys[3]
    side = max(np.linalg.norm(eyes - mouth), 1) / 0.2615
    k = 96 / side
    left = (eyes[0] + mouth[0]) / 2 - 0.478 * side
    top = (eyes[1] + mouth[1]) / 2 - 0.392 * side
    return np.array([[k, 0, -left * k], [0, k, -top * k]])
