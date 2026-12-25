"""Names of people, videos lying on their side, and people far away from the camera."""
import subprocess

import imageio_ffmpeg
import numpy as np
import pytest
from conftest import GRID, TALK, needs_faces, needs_models

from models.visual_speech_model import AVSR_TOKENS
from pipeline import decoder, names
from pipeline.inference import read_clip
from pipeline.preprocessing import choose_view, scan_clip


class FakeModels:
    """Stands in for the network: the lips 'show' the given name, and the blind guess prefers a common one."""

    def __init__(self, shown, usual):
        self.shown, self.usual = decoder.avsr_ids(shown), decoder.avsr_ids(usual)

    def next_avsr(self, prefixes, memory):
        wanted, out = self.shown if memory == "lips" else self.usual, np.full((len(prefixes), len(AVSR_TOKENS)), -12.0)
        for row, p in zip(out, prefixes):
            told = list(p[1 + len(decoder.avsr_ids("my name is")):])
            if told == wanted[:len(told)] and len(told) < len(wanted):
                row[wanted[len(told)]] = -0.5
        return out


class Blind:
    avsr = "blind"


@pytest.mark.parametrize("name", ["Huzaifa Siddiqui", "Priya Sharma", "Gurpreet Singh", "Maria Fernandes", "Rustom Irani", "Tenzin"])
def test_every_community_is_in_the_list_and_can_be_found(name):
    found = names.search(FakeModels(name, "john smith"), {"avsr": "lips"}, Blind, "my name is")
    assert found[0][0] == name


def test_typed_names_are_preferred_and_strange_input_is_harmless():
    fake = FakeModels("Zorblax Quimby", "john smith")
    assert names.search(fake, {"avsr": "lips"}, Blind, "my name is")[0][0] != "Zorblax Quimby"
    assert names.search(fake, {"avsr": "lips"}, Blind, "my name is", ("zorblax quimby",))[0][0] == "Zorblax Quimby"
    names.search(fake, {"avsr": "lips"}, Blind, "my name is", ("", "123", "<b>Ann</b>", "हुज़ैफ़ा"))


def test_names_are_expected_only_after_certain_words():
    said = [{"text": "my name is joseph i love it", "score": 0.0}, {"text": "my name is those if i love it", "score": -1.0}]
    assert names.places(said)[0][0] == "my name is"
    assert names.places([{"text": "we can do it again", "score": 0.0}]) == []
    assert names.places([{"text": "this is really exciting", "score": 0.0}, {"text": "this is really exciting too", "score": -2.0}]) == []
    assert names.disputed(said) == [3]


def test_a_name_goes_into_the_sentence_and_is_marked():
    x = np.random.default_rng(0).normal(size=(80, len(AVSR_TOKENS)))
    old = [{"text": t, "start": i, "end": i + .5, "label": "Recognised", "chance": .9, "alternatives": [], "features": []}
           for i, t in enumerate("my name is joseph i love it".split())]
    found = {"before": "my name is", "name": "Huzaifa Siddiqui", "after": "i love it", "others": ["Yosef Siddiqui"], "replaced": "joseph"}
    out = names.put_in(old, found, {"ctc": [x - np.log(np.exp(x).sum(1, keepdims=True))]}, 0)
    assert [w["text"] for w in out] == "my name is Huzaifa Siddiqui i love it".split()
    assert [w["label"] for w in out] == ["Recognised"] * 3 + ["Uncertain"] * 2 + ["Recognised"] * 3
    assert [a["text"] for a in out[3]["alternatives"]] == ["Yosef", "joseph"]


@needs_models
def test_no_name_is_invented(models):
    scan = scan_clip(GRID)
    words = [w for p in read_clip(models, scan, scan.people, expected=("Huzaifa Siddiqui", "Priya")) for w in p["words"]]
    assert words and not any(w.get("name") for w in words)


def make(source, target, *filters):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(source), "-an", "-t", "2", "-filter_complex", ",".join(filters),
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "14", "-pix_fmt", "yuv420p", str(target)], check=True)
    return target


@needs_faces
@pytest.mark.parametrize("filters,turn", [("null", 0), ("transpose=2", 90), ("hflip,vflip", 180), ("transpose=1", 270)])
def test_a_video_on_its_side_is_turned_upright(tmp_path, filters, turn):
    scan = scan_clip(make(GRID, tmp_path / "v.mp4", filters), preview=tmp_path / "preview.mp4")
    face = scan.people[0].tracks[0].frames[10]["keys"]
    assert scan.turned == turn and len(scan.people) == 1
    assert face[3][1] > face[0][1] and scan.width > scan.height                 # mouth below the eyes
    assert (tmp_path / "preview.mp4").stat().st_size > 2000


@needs_faces
def test_a_person_far_away_is_read_from_the_original_pixels(tmp_path):
    far = make(TALK, tmp_path / "far.mp4", "pad=3840:2160:(ow-iw)/2:(oh-ih)/2:gray")
    view = choose_view(far)
    assert view.side == 3840
    scan = scan_clip(far, view=view)
    assert len(scan.people) == 2 and min(m["width"] for m in scan.people[0].tracks[0].frames.values()) > 25
