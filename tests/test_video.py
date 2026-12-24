"""Upload checks, working copies and hashes."""
import hashlib

import numpy as np
import pytest
from conftest import GRID, write_video

import config
from forensic.hashing import sha256_of_file
from pipeline import video_loader
from utils.validation import VideoProblem, check_video


def noise(n=25, size=(120, 160)):
    return [np.random.default_rng(i).integers(0, 255, (*size, 3), np.uint8) for i in range(n)]


def test_facts_of_a_real_clip():
    info = check_video(GRID)
    assert (info.width, info.height, info.frames, info.fps) == (360, 288, 75, 25)
    assert abs(info.duration - 3) < 0.05 and info.had_audio and not info.warnings


@pytest.mark.parametrize("name,data,words", [
    ("a.mp4", b"", "empty"), ("a.mp4", b"this is not a video" * 50, "damaged"), ("a.exe", b"MZ", "not a supported"), ("noextension", b"x", "not a supported")])
def test_bad_files_get_a_clear_message(tmp_path, name, data, words):
    f = tmp_path / name
    f.write_bytes(data)
    with pytest.raises(VideoProblem, match=words):
        check_video(f)


def test_cut_off_file(tmp_path):
    f = tmp_path / "half.mp4"
    whole = write_video(tmp_path / "whole.mp4", noise()).read_bytes()
    f.write_bytes(whole[:len(whole) // 2])
    try:
        assert any("damaged" in w for w in check_video(f).warnings)
    except VideoProblem as problem:
        assert "damaged" in str(problem)


def test_length_limits(tmp_path, monkeypatch):
    with pytest.raises(VideoProblem, match="nothing to read"):
        check_video(write_video(tmp_path / "s.mp4", noise(5)))
    monkeypatch.setattr(config, "MAX_SECONDS", 1)
    with pytest.raises(VideoProblem, match="limit is 1 second"):
        check_video(write_video(tmp_path / "l.mp4", noise(60)))


def test_slow_video_gives_a_warning_and_keeps_its_timing(tmp_path):
    f = write_video(tmp_path / "slow.mp4", noise(20), fps=10)
    assert any("pictures per second" in w for w in check_video(f).warnings)
    assert abs(len(list(video_loader.frames(f))) - 50) <= 2             # 2 seconds at 25 pictures per second


def test_original_is_never_changed_and_sound_is_dropped(tmp_path):
    f = write_video(tmp_path / "sound.mp4", noise(30), audio=True)
    before = sha256_of_file(f)
    assert before == hashlib.sha256(f.read_bytes()).hexdigest()
    list(video_loader.frames(f))
    preview = video_loader.preview_mp4(f, tmp_path / "p.mp4")
    assert sha256_of_file(f) == before
    assert check_video(f).had_audio and not check_video(preview).had_audio


def test_known_hash(tmp_path):
    (tmp_path / "x").write_bytes(b"abc")
    assert sha256_of_file(tmp_path / "x") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
