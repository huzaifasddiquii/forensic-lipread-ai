"""Names of people, videos lying on their side, and people far away from the camera."""
import subprocess

import imageio_ffmpeg
import numpy as np
import pytest
from conftest import GRID, TALK, needs_faces, needs_models

from models.visual_speech_model import AVSR_TOKENS
from pipeline import decoder, names, sounds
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


def finder(models=None, expected=()):
    out = names.Finder.__new__(names.Finder)
    out.models, out.expected, out.avsr = models, expected, "blind"
    return out


def spelled(shown, expected=()):
    return finder(FakeModels(shown, "john smith"), expected).by_spelling({"avsr": "lips"}, "my name is")


@pytest.mark.parametrize("name", ["Huzaifa Siddiqui", "Priya Sharma", "Gurpreet Singh", "Maria Fernandes", "Rustom Irani", "Tenzin"])
def test_every_community_is_in_the_list_and_can_be_found(name):
    assert spelled(name)[0] == name


def test_typed_names_are_preferred_and_strange_input_is_harmless():
    assert spelled("Zorblax Quimby")[0] != "Zorblax Quimby"
    assert spelled("Zorblax Quimby", ("zorblax quimby",))[0] == "Zorblax Quimby"
    spelled("Zorblax", ("", "123", "<b>Ann</b>", "हुज़ैफ़ा"))


def test_every_name_has_sounds_and_spellings_that_look_alike_are_one():
    for word in {n for group in names.lists() for n in group}:
        for way in sounds.spoken(word):
            assert way and set(way) <= {*sounds.PHONES, *sounds.GROUPS}, word
    same = lambda *n: len({sounds.looks(sounds.spoken(x)[0]) for x in n}) == 1                    # noqa: E731
    assert same("Huzaifa", "Huzefa", "Hozefa") and same("Siddiqui", "Siddiqi", "Siddique") and same("Sheikh", "Shaikh")
    assert not same("Huzaifa", "Yosef") and not same("Priya", "Rahul")
    f = finder()
    f.usual = [{}, {}]
    for group, usual in zip(names.lists(), f.usual):
        for n in sorted(group, key=lambda n: -group[n]):
            usual.setdefault(sounds.looks(sounds.spoken(n)[0]), n)
    assert f.show("Hozefa Siddiqi") == "Huzaifa Siddiqui"
    f.expected = ("Hozefa Siddiqi",)
    assert f.show("Hozefa Siddiqi") == "Hozefa Siddiqi"                         # what the user typed is never changed


def test_a_beat_may_reach_into_the_next_word_by_one_consonant_only():
    count, arcs = sounds.pieces(names._sounds("Huzaifa Siddiqui")[0])
    beats = {p for _, _, p in arcs}
    assert count == 6 and ("F", "a", "S") in beats and ("F", "a") in beats and ("F", "a", "S", "IH") not in beats


class FakeUnits:
    """The lips show these beats: {picture: sounds}. Everything else fits badly."""

    def __init__(self, beats):
        self.beats = beats

    def rows(self, pieces):
        return pieces

    def look(self, seen, pieces):
        out = np.full((len(pieces), len(seen["ctc"][0])), -14.0)
        for t, sound in self.beats.items():
            out[[i for i, p in enumerate(pieces) if p == sound], t] = -4.0
        return out


def quiet(frames, beats, text):
    """What CTC says about a clip: the words of a text at the given pictures, blank elsewhere, unclear at the beats of the name."""
    p = np.full((frames, len(AVSR_TOKENS)), 1e-7)
    p[:, 0] = 1
    for t in beats:
        p[t, 0] = 0.1
    for t, token in text.items():
        p[t, 0], p[t, token] = 0.01, 1
    return {"ctc": [np.log(p / p.sum(1, keepdims=True))]}


def test_a_name_is_found_by_its_beats():
    beats = {30: ("HH", "u", "Z"), 40: ("Z", "ai", "F"), 50: ("F", "a", "S"), 60: ("S", "IH"), 66: ("D", "IH", "K", "IY")}
    before, after = decoder.avsr_ids("my name is"), decoder.avsr_ids("i love it")
    enc = quiet(100, beats, dict(zip([5, 12, 20], before)) | dict(zip([75, 82, 90], after)))
    place = names.Place(enc, "my name is", [["joseph", "i", "love", "it"]], "my name is joseph i love it")
    many = ["Huzaifa Siddiqui", "Yosef Siddiqui", "Huzaifa", "Priya Sharma", "Huzaifa Khan", "John Smith"]
    fit = place.fit(FakeUnits(beats), {n: names._sounds(n) for n in many})
    assert max(fit, key=lambda n: fit[n][0]) == "Huzaifa Siddiqui" and fit["Huzaifa Siddiqui"][1] == "i love it"


def test_the_opening_is_seen_even_if_it_was_misread():
    enc = quiet(100, [], dict(zip([5, 12, 20], decoder.avsr_ids("my name is"))))
    assert names.openings(enc) == {"my name is": 0.9}
    read = [{"text": "but it means to save us", "score": 0.0}]
    before, rests, likely = names.places(read, names.openings(enc))[0]
    assert (before, likely) == ("my name is", 0.9) and rests == [read[0]["text"].split()]
    assert names.openings(quiet(100, [], {5: decoder.avsr_ids("maybe")[0]})) == {}
    assert names.Place(enc, "my name is", rests, read[0]["text"]).instead_of("")[0] == read[0]["text"]          # all of it is replaced


def test_a_long_beat_is_not_counted_several_times():
    enc = quiet(60, [], {})
    enc["ctc"][0][20:40, 0] = np.log(0.1)
    fit = names.Place(enc, "", [[]], "").fit(FakeUnits({20: ("HH", "u", "Z")}), {"Huz": [("HH", "u", "Z")]})["Huz"][0]
    for t in range(20, 40):
        enc["ctc"][0][t, 0] = np.log(0.1)
    longer = names.Place(enc, "", [[]], "").fit(FakeUnits({t: ("HH", "u", "Z") for t in range(20, 40)}), {"Huz": [("HH", "u", "Z")]})["Huz"][0]
    assert longer <= fit + 1e-6


def test_names_are_expected_only_after_certain_words():
    said = [{"text": "my name is joseph i love it", "score": 0.0}, {"text": "my name is those if i love it", "score": -1.0}]
    assert names.places(said)[0][0] == "my name is"
    assert names.places([{"text": "we can do it again", "score": 0.0}]) == []
    assert names.places([{"text": "this is really exciting", "score": 0.0}, {"text": "this is really exciting too", "score": -2.0}]) == []
    assert names.disputed(said) == [3]


def test_after_i_am_a_name_must_fit_much_better(monkeypatch):
    monkeypatch.setattr(names, "compare", lambda *a: {"gain": 9.4, "name": "Satyanarayana Gomes"})
    enc = lambda words: quiet(100, [], dict(zip(range(5, 90, 8), decoder.avsr_ids(words))))                  # noqa: E731
    said = lambda words: [{"text": words + " starting up", "score": 0.0}]                                     # noqa: E731
    assert names.read_names(finder(), enc("i'm"), said("i'm")) is None
    assert names.read_names(finder(), enc("my name is"), said("my name is"))["gain"] == 9.4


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


def test_rows_of_a_long_list_are_kept_on_disk(tmp_path, monkeypatch):
    """The second reading gets the same numbers from the disk, and a damaged file is simply made again."""
    from models import sound_units
    monkeypatch.setattr(sound_units.config, "WEIGHTS", tmp_path)
    monkeypatch.setattr(sound_units, "LONG", 2)
    pieces = [("HH", "UW"), ("Z", "EY"), ("F", "AA"), ("S", "IH", "D")]
    first = sound_units.SoundUnits().rows(pieces)
    file, = tmp_path.iterdir()
    assert np.array_equal(sound_units.SoundUnits().rows(pieces), first)
    file.write_bytes(b"broken")
    units = sound_units.SoundUnits()
    assert np.array_equal(units.rows(pieces), first)
    assert np.allclose(units.rows([pieces[2], ("M", "AA")])[0], first[2])       # old and new pieces together
