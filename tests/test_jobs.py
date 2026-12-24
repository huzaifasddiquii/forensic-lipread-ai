"""The helper process: small enough for a free server, and a crash in it never takes the app down."""
import os
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
import pytest
from conftest import GRID, ROOT, TALK, needs_faces, needs_models
from streamlit.testing.v1 import AppTest

from models.mouth_extractor import cut_mouths
from models.visual_speech_model import LipReadingModels
from pipeline import jobs
from pipeline.inference import read_clip
from pipeline.preprocessing import scan_clip
from utils.validation import VideoProblem


@pytest.fixture
def helper(monkeypatch):
    """The process that was started last."""
    started, real = [], subprocess.Popen

    def popen(cmd, **kw):
        started.append(real(cmd, **kw))
        return started[-1]
    monkeypatch.setattr(jobs.subprocess, "Popen", popen)
    return started


def prepare(folder, video=TALK, progress=lambda share, text: None):
    return jobs.run("prepare", progress, path=str(video), name=video.name, folder=str(folder))


@needs_faces
def test_same_result_as_without_a_helper(tmp_path, talk_scan):
    out = prepare(tmp_path)
    a, b = (s.people[0].tracks[0].frames for s in (out["scan"], talk_scan))
    assert list(a) == list(b) and out["scan"].frames == 225 and (tmp_path / "preview.mp4").stat().st_size > 10000
    for x, y in zip(cut_mouths(a, range(40, 60)), cut_mouths(b, range(40, 60))):       # from disk and from memory
        assert np.array_equal(x, y)


@needs_faces
@pytest.mark.skipif(os.name != "posix", reason="uses signals")
def test_a_killed_helper_becomes_a_message(tmp_path, helper):
    with pytest.raises(MemoryError):
        prepare(tmp_path, progress=lambda share, text: helper[-1].kill())       # what a server does when memory runs out
    assert prepare(tmp_path)["scan"].people                                     # and the next video works


@needs_faces
def test_leaving_the_page_stops_the_work(tmp_path, helper):
    class Left(BaseException):
        pass

    def leave(share, text):
        raise Left
    with pytest.raises(Left):
        prepare(tmp_path, progress=leave)
    assert helper[-1].poll() is not None
    assert jobs._turn.acquire(timeout=1)                                        # the next visitor is not blocked
    jobs._turn.release()


def test_reasons_come_through(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nonsense" * 100)
    with pytest.raises(VideoProblem, match="damaged"):
        prepare(tmp_path, bad)


@needs_faces
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_4k_phone_video_fits_on_a_small_server(tmp_path):
    big = tmp_path / "phone.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(TALK), "-t", "3", "-vf", "scale=3840:2160,setsar=1,fps=30",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(big)], check=True)
    code = (f"import sys, resource; sys.path.insert(0, {str(ROOT)!r}); from pipeline import jobs\n"
            f"out = jobs.run('prepare', path={str(big)!r}, name='phone.mp4', folder={str(tmp_path)!r})\n"
            "print(out['scan'].width, len(out['scan'].people), resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024)")
    width, people, megabytes = map(int, subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()[-3:])
    assert (width, people) == (1920, 2) and megabytes < 700


@needs_models
def test_throwing_networks_out_changes_nothing(models):
    scan = scan_clip(GRID)
    lean = LipReadingModels("best", keep=False)
    a, b = (read_clip(m, scan, scan.people) for m in (models, lean))
    assert a[0]["words"] == b[0]["words"] and a[0]["detail"] == b[0]["detail"] and not lean.net


@needs_faces
def test_the_page_explains_a_full_server(monkeypatch):
    def full(*args, **values):
        raise MemoryError
    monkeypatch.setattr(jobs, "run", full)
    app = AppTest.from_string(f"import sys; sys.path.insert(0, {str(ROOT)!r})\nfrom ui import pages\npages.upload()", default_timeout=60).run()
    next(b for b in app.button if "example" in b.label).click().run()
    assert not app.exception and "more memory" in app.error[0].value and not app.session_state["clips"]
