"""Find the mouth in every frame and cut it out as a small grayscale picture."""
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import config
from download import get_face_model

LEFT, RIGHT = 61, 291       # MediaPipe point numbers of the two mouth corners
BOX = 2.2                   # box width = 2.2 x mouth width, so lips, chin and cheeks fit in
MAX_FRAMES = 250            # 10 seconds; GRID clips are only 3 seconds


class MouthError(ValueError):
    """The video can't be used. The message says why."""


def read_video(path):
    """Read a video as a list of BGR frames at 25 frames per second."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = fps / config.FPS if 1 <= fps <= 240 else 1.0
    frames, i, want = [], 0, 0.0
    while len(frames) < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        while round(want) <= i and len(frames) < MAX_FRAMES:    # skip or repeat to reach 25 fps
            frames.append(frame)
            want += step
        i += 1
    cap.release()
    if not frames:
        raise MouthError("the video is empty or can't be opened")
    return frames


def find_corners(frames):
    """Returns (frames, 2 corners, x and y) in pixels, and the number of frames with no face."""
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(get_face_model())),
        running_mode=vision.RunningMode.VIDEO, num_faces=1)
    pts = np.full((len(frames), 2, 2), np.nan)
    with vision.FaceLandmarker.create_from_options(options) as finder:
        for t, frame in enumerate(frames):
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = finder.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t * 1000 // config.FPS)
            if result.face_landmarks:
                face = result.face_landmarks[0]
                pts[t] = [[face[p].x * w, face[p].y * h] for p in (LEFT, RIGHT)]
    missing = np.isnan(pts[:, 0, 0])
    if missing.mean() > 0.5:
        raise MouthError("no clear face in more than half of the frames")
    good = np.flatnonzero(~missing)                 # fill the gaps from the frames around them
    for c in range(2):
        for d in range(2):
            pts[:, c, d] = np.interp(np.arange(len(frames)), good, pts[good, c, d])
    return pts, int(missing.sum())


def crop_mouths(frames, pts):
    """Cut the same size of box in every frame. Returns uint8 (frames, 50, 100).

    The box size comes from the median mouth width of the whole clip, not from each frame.
    Lips get narrow for "two" and wide for "three". If the box shrank and grew with the lips,
    every mouth would look equally wide and the model would lose that clue.
    """
    width = max(8.0, np.median(np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1)) * BOX)
    size = (round(width), round(width * config.MOUTH_H / config.MOUTH_W))
    centre = pts.mean(axis=1)
    padded = np.pad(centre, ((2, 2), (0, 0)), mode="edge")      # 5-frame average stops the box shaking
    centre = np.stack([np.convolve(padded[:, d], np.ones(5) / 5, "valid") for d in range(2)], 1)
    out = np.empty((len(frames), config.MOUTH_H, config.MOUTH_W), np.uint8)
    for t, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        patch = cv2.getRectSubPix(gray, size, (float(centre[t, 0]), float(centre[t, 1])))
        out[t] = cv2.resize(patch, (config.MOUTH_W, config.MOUTH_H), interpolation=cv2.INTER_LINEAR)
    return out


def video_to_mouths(path):
    """The full step: video file in, (frames, 50, 100) mouth pictures out."""
    frames = read_video(path)
    pts, _ = find_corners(frames)
    return crop_mouths(frames, pts)
