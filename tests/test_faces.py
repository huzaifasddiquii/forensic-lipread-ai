"""Finding, following and separating people, and cutting out their mouths."""
import numpy as np
import pytest
from conftest import needs_faces, write_video

from forensic import quality_analysis as quality
from models.face_tracker import FaceTracker
from models.mouth_extractor import STANDARD, cut_mouths
from pipeline.inference import _split, speech_parts
from pipeline.preprocessing import scan_clip


def test_tracker_keeps_two_people_apart_when_they_pass_close():
    t = FaceTracker()
    for i in range(40):
        t.update(i, np.array([[100 + 2 * i, 100, 60, 80, .9], [300 - 2 * i, 220, 60, 80, .9]]))
    tracks = t.finish()
    assert len(tracks) == 2 and sorted(int(tr.box[1]) for tr in tracks) == [100, 220]


def test_tracker_survives_a_short_gap_but_not_a_long_one_or_a_cut():
    box = np.array([[100, 100, 60, 80, .9]])
    for gap, cut, expected in ((8, False, 1), (20, False, 2), (2, True, 2)):
        t = FaceTracker()
        for i in range(10):
            t.update(i, box)
        if cut:
            t.cut()
        for i in range(10, 10 + gap):
            t.expire(i)
        for i in range(10 + gap, 20 + gap):
            t.update(i, box)
        assert len(t.finish()) == expected


@needs_faces
def test_two_people_are_found_and_numbered_from_left_to_right(talk_scan):
    assert [p.id for p in talk_scan.people] == ["P1", "P2"] and talk_scan.shots == 1
    left, right = (np.median([m["box"][0] for m in quality.person_frames(p).values()]) for p in talk_scan.people)
    assert left < 360 < right
    assert all(quality.describe(p, talk_scan.frames)["grade"] == "Good" for p in talk_scan.people)


@needs_faces
def test_turns_are_given_to_the_right_person(talk_scan):
    parts = {p.id: speech_parts(p.tracks[0].frames, talk_scan.frames) for p in talk_scan.people}
    assert len(parts["P1"]) == 2 and len(parts["P2"]) == 1          # they talk in the order P1, P2, P1
    assert parts["P1"][0][0] < parts["P2"][0][0] < parts["P1"][1][0]


@needs_faces
def test_mouth_pictures_are_aligned(talk_scan):
    frames = talk_scan.people[0].tracks[0].frames
    lips, faces = cut_mouths(frames, range(20, 60))
    assert lips.shape == faces.shape == (40, 88, 88) and lips.dtype == np.uint8
    assert lips.std() > 8 and STANDARD.shape == (4, 2)
    assert np.abs(np.diff(lips.astype(int), axis=0)).mean() < 12    # neighbors look alike, so the crop does not jump


@needs_faces
def test_camera_cut_starts_a_new_shot(tmp_path, grid_frames):
    other = [np.full_like(grid_frames[0], (30, 200, 40)) for _ in range(20)]
    scan = scan_clip(write_video(tmp_path / "cut.mp4", grid_frames[:30] + other + grid_frames[30:60]))
    assert scan.shots == 3 and len(scan.people) == 1 and scan.people[0].grouped


@needs_faces
def test_no_face(tmp_path):
    assert scan_clip(write_video(tmp_path / "empty.mp4", [np.full((240, 320, 3), 90, np.uint8)] * 30)).people == []


@needs_faces
def test_small_face_is_still_found_and_reported_as_poor(tmp_path, grid_frames):
    import cv2
    wide = []
    for f in grid_frames[:40]:
        canvas = np.full((540, 960, 3), 70, np.uint8)
        canvas[200:315, 400:544] = cv2.resize(f, (144, 115), interpolation=cv2.INTER_AREA)
        wide.append(canvas)
    scan = scan_clip(write_video(tmp_path / "far.mp4", wide))
    assert len(scan.people) == 1
    q = quality.describe(scan.people[0], scan.frames)
    assert q["mouth_pixels"] < 22 and q["grade"] in ("Fair", "Poor") and q["reasons"]


@needs_faces
def test_cup_in_front_of_the_mouth_is_noticed(tmp_path, grid_frames, talk_scan):
    import cv2
    lips, _ = cut_mouths(talk_scan.people[1].tracks[0].frames, range(75, 150))
    assert not quality.covered_frames(lips).any()
    spoiled = [f.copy() for f in grid_frames]
    for f in spoiled[30:50]:                                        # this mouth is near x 190, y 220 in every frame
        cv2.rectangle(f, (150, 195), (230, 275), (215, 218, 220), -1)
    scan = scan_clip(write_video(tmp_path / "cup.mp4", spoiled))
    frames = scan.people[0].tracks[0].frames
    flags = quality.covered_frames(cut_mouths(frames, range(scan.frames))[0])
    gone = [t for t in range(33, 47) if t not in frames]
    assert flags[33:47].mean() > 0.7 or len(gone) > 7
    assert not flags[:27].any() and not flags[53:].any()


def test_long_speech_is_cut_into_short_parts_without_gaps():
    active = np.abs(np.sin(np.arange(2000) / 17))
    parts = _split(0, 2000, active)
    assert parts[0][0] == 0 and parts[-1][1] == 2000
    assert all(a[1] == b[0] for a, b in zip(parts, parts[1:])) and max(b - a for a, b in parts) <= 225


@pytest.mark.parametrize("empty", [{}])
def test_nobody_talks(empty):
    assert speech_parts(empty, 100) == []
