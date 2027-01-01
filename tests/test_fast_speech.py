"""Fast speech is shown to the networks in slow motion."""
import copy

import numpy as np
import pytest
from conftest import GRID, needs_models

import config
from pipeline import slow_motion
from pipeline.inference import read_clip
from pipeline.preprocessing import scan_clip


def test_slow_motion_is_tried_when_speech_is_fast_or_unsure():
    said = [{"text": "maybe tomorrow it will be cold", "score": -1.0}]
    assert slow_motion.syllables(said[0]["text"]) == 9
    step = slow_motion.next_step
    assert step(1.0, said, -0.2, 2 * config.FPS) is None                                 # 4.5 syllables per second, and sure
    assert step(1.0, said, -0.2, config.FPS) == 1.5 and step(1.0, said, -2.0, 2 * config.FPS) == 1.5
    assert step(1.5, said, -2.0, 2 * config.FPS) is None and step(1.5, said, -0.2, config.FPS) == 2.0
    assert step(2.0, said, -0.2, 10) is None and step(1.0, [], -np.inf, 10) is None


def test_a_clear_reading_is_more_certain():
    ctc = lambda p: [np.log(np.array([[1 - p - 1e-6, p, 1e-6], [1 - 2e-6, 1e-6, 1e-6]]))]      # noqa: E731
    good, bad = [{"text": "it will be cold", "score": -0.5}], [{"text": "it will be cold", "score": -4.0}]
    assert slow_motion.certainty(good, ctc(.9)) > slow_motion.certainty(good, ctc(.6)) > slow_motion.certainty(bad, ctc(.6))
    assert slow_motion.certainty([], ctc(.9)) == -np.inf


def test_pictures_in_between_show_the_movement():
    y, x = np.mgrid[:88, :88]
    pictures = np.stack([255 * np.exp(-((x - 30 - 4 * t) ** 2 + (y - 44) ** 2) / 60) for t in range(6)]).astype(np.uint8)
    slow = slow_motion.slowed(pictures, 2)
    assert slow.shape == (11, 88, 88) and slow.dtype == np.uint8 and np.array_equal(slow[0], pictures[0])
    middle = [(p * x).sum() / p.sum() for p in slow.astype(float)]
    assert middle == pytest.approx([30 + 2 * t for t in range(11)], abs=0.8)            # moved half as far, not two faded copies
    assert slow[1].max() > 0.9 * pictures[0].max()


@needs_models
def test_a_fast_clip_is_read_in_slow_motion_with_the_right_times(models):
    scan = copy.deepcopy(scan_clip(GRID))
    track = scan.people[0].tracks[0]
    kept = [f for f in sorted(track.frames) if f % 2 == 0]                               # spoken twice as fast
    track.frames, scan.frames = {f // 2: track.frames[f] for f in kept}, scan.frames // 2
    piece = read_clip(models, scan, scan.people, find_names=False)[0]
    assert piece["detail"]["slow_motion"] in (1.0, 1.5, 2.0)
    times = [t for w in piece["words"] for t in (w["start"], w["end"])]
    assert times == sorted(times) and piece["start"] <= times[0] and times[-1] <= piece["end"] + 0.1
    assert len(piece["words"]) >= 4
