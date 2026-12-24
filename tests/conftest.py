import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from utils.downloads import missing  # noqa: E402

GRID = ROOT / "tests/data/grid_lrwp9a.mpg"                  # "lay red with p nine again" (GRID corpus, CC BY 4.0)
TALK = ROOT / "assets/example_conversation.mp4"

needs_faces = pytest.mark.skipif(bool(missing(["detector", "landmarks"])), reason="face models are not downloaded")
needs_models = pytest.mark.skipif(bool(missing(config.ENGINES["best"]["files"])), reason="lip-reading models are not downloaded")


def write_video(path, frames, fps=25, audio=False):
    h, w = frames[0].shape[:2]
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=440", "-shortest"]
    p = subprocess.Popen(cmd + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()
    return path


@pytest.fixture(scope="session")
def grid_frames():
    from pipeline.video_loader import frames
    return [f.copy() for _, f in frames(GRID)]


@pytest.fixture(scope="session")
def talk_scan():
    from pipeline.preprocessing import scan_clip
    return scan_clip(TALK)


@pytest.fixture(scope="session")
def models():
    from models.visual_speech_model import LipReadingModels
    return LipReadingModels("best")
