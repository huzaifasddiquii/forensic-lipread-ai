"""Checks an uploaded video before any work starts, with clear reasons when it can't be used."""
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg

import config
from pipeline.video_loader import open_video


class VideoProblem(ValueError):
    """The video can't be used. The message is written for the person using the app."""


@dataclass
class VideoInfo:
    name: str
    size_bytes: int
    container: str
    codec: str
    width: int
    height: int
    fps: float
    frames: int
    duration: float
    had_audio: bool
    warnings: list

    def as_dict(self):
        return asdict(self)


def _probe_text(path):
    """What ffmpeg says about the file. (ffmpeg writes this to stderr.)"""
    out = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(path)],
                         capture_output=True, text=True, errors="replace", timeout=60)
    return out.stderr


def check_video(path, name=None):
    path = Path(path)
    name = name or path.name
    ext = Path(name).suffix.lower().lstrip(".")
    if ext not in config.VIDEO_TYPES:
        raise VideoProblem(f"{name} is not a supported video. Use {', '.join(t.upper() for t in config.VIDEO_TYPES[:3])}.")
    size = path.stat().st_size
    if size == 0:
        raise VideoProblem(f"{name} is empty.")
    if size > config.MAX_UPLOAD_MB * 1024 ** 2:
        raise VideoProblem(f"{name} is larger than {config.MAX_UPLOAD_MB} MB. Cut out the part you need.")

    text = _probe_text(path)
    video = re.search(r"Stream #.*?: Video: (\w+)", text)
    if not video:
        raise VideoProblem(f"{name} has no readable picture. The file is damaged or is not a video.")
    cap = open_video(path)
    ok, frame = cap.read()
    fps, promised = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if not ok or frame is None:
        raise VideoProblem(f"{name} can't be opened. The file is damaged or incomplete.")
    if not 1 <= fps <= 240:
        rate = re.search(r"([\d.]+) fps", text)
        fps = float(rate.group(1)) if rate else 25.0

    frames, duration = _count_frames(path, fps)
    if duration < config.MIN_SECONDS:
        raise VideoProblem(f"{name} is only {duration:.1f} seconds long. There is nothing to read.")
    if duration > config.MAX_SECONDS:
        raise VideoProblem(f"{name} is {duration:.0f} seconds long. The limit is {config.MAX_SECONDS} seconds, "
                           "so cut out the part you need.")
    h, w = frame.shape[:2]
    warnings = []
    if fps < 20:
        warnings.append(f"Only {fps:.0f} pictures per second. Fast lip movements are lost, so expect more mistakes.")
    if min(w, h) < 200:
        warnings.append(f"Very small picture ({w} x {h}). Expect more mistakes.")
    if 0 < frames < 0.9 * promised < 1e6 or re.search(r"corrupt|invalid|error while", text, re.I):
        warnings.append("The file looks damaged or cut off. Only the part that can be opened is used.")
    kind = re.search(r"Input #0, ([\w,]+?),? from", text)
    return VideoInfo(name, size, (ext if not kind or ext in kind.group(1).split(",") else kind.group(1).split(",")[0]), video.group(1), w, h, round(fps, 3),
                     frames, round(duration, 3), "Audio:" in text, warnings)


def _count_frames(path, fps):
    """Number of pictures and length in seconds, from the list of pictures in the file. The header is often wrong.

    The pictures are not decoded for this, so it takes a moment even for a big 4K video.
    """
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy",
           "-t", str(config.MAX_SECONDS + 5), "-f", "framecrc", "-"]
    lines = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=120).stdout.splitlines()
    unit = next((l.split(":")[1] for l in lines if l.startswith("#tb")), "1/1000")
    unit = int(unit.split("/")[0]) / int(unit.split("/")[1])
    times = [int(l.split(",")[2]) for l in lines if l and l[0] != "#"]
    known = [t * unit for t in times if t > -2 ** 62]                   # some old formats leave out the time
    last = max(known) - min(known) if known else 0.0
    return len(times), last + 1 / fps if len(known) > 0.5 * len(times) else len(times) / fps


def to_json(data):
    return json.dumps(data, indent=2, ensure_ascii=False)
