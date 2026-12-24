"""Exports and the app itself."""
import csv
import io
import json

import pytest
from conftest import ROOT, TALK, needs_faces
from streamlit.testing.v1 import AppTest

import config
from forensic import metadata, report_generator
from utils.validation import check_video


@pytest.fixture
def result():
    word = lambda t, s, label, alt=(): {"text": t, "start": s, "end": s + .3, "label": label, "chance": .9, "features": [1, 2, 3],     # noqa: E731
                                        "lip_evidence": -.1, "agreement": 1, "alternatives": [{"text": a, "share": .1} for a in alt]}
    quality = {"grade": "Good", "reasons": [], "mouth_pixels": 40, "head_turn_degrees": 5, "first_seen": 0, "last_seen": 9, "frames_seen": 225}
    return {"names": {"0:P1": "=HYPERLINK(1)", "0:P2": "Ravi रवि <b>"},
            "turns": [{"clip": 0, "person": "P1", "start": 0, "end": 1, "at_the_same_time": False, "segments": [],
                       "words": [word("hello", 0, "Recognised"), word("pat", .5, "Uncertain", ["bat"])]},
                      {"clip": 0, "person": "P2", "start": 2, "end": 3, "at_the_same_time": True, "segments": [],
                       "words": [word("hidden", 2, "Unintelligible")]}],
            "clips": [{"file": metadata.file_facts(TALK, check_video(TALK)), "shots": 1,
                       "people": [{"id": p, "name": n, "read": True, "quality": quality, "hidden": [(1, 2)]} for p, n in (("P1", "A"), ("P2", "B"))]}],
            "processing": metadata.processing_facts("best", "open", "CPU")}


def test_txt_has_disclaimer_and_hides_unclear_words(result):
    text = report_generator.as_txt(result)
    assert config.DISCLAIMER in text and "hello pat(?)" in text and "[unclear]" in text and "hidden" not in text


def test_json_is_complete_and_explains_its_numbers(result):
    data = json.loads(report_generator.as_json(result))
    assert data["disclaimer"] and data["limitations"] and "not a probability" in data["reading_the_numbers"]["raw_score"]
    assert data["clips"][0]["file"]["sha256"] and "features" not in data["turns"][0]["words"][0] and data["processing"]["models"]
    assert str(ROOT) not in json.dumps(data)                    # no private paths


def test_csv_cannot_start_a_formula(result):
    rows = list(csv.DictReader(io.StringIO(report_generator.as_csv(result))))
    assert len(rows) == 3 and rows[0]["speaker"].startswith("'=")


def test_pdf(result):
    files, prints = report_generator.bundle(result)
    assert files["report.pdf"].startswith(b"%PDF") and len(files["report.pdf"]) > 20000 and set(files) == set(prints)


def test_every_page_opens_without_a_video():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception and any(config.DISCLAIMER in str(h.proto) for h in app.get("html"))
    for page in ("upload", "faces", "read", "transcript", "report", "download"):
        app = AppTest.from_string(f"import sys; sys.path.insert(0, {str(ROOT)!r})\nimport streamlit as st\nfrom ui import pages\n"
                                  f"pages.PAGES.update({{k: None for k in ('upload','read','faces')}})\npages.{page}()", default_timeout=60).run()
        assert not app.exception, page
        assert app.title[0].value


@needs_faces
def test_upload_needs_permission_and_finds_faces():
    script = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\nfrom ui import pages\n"
              "pages.PAGES.update({k: None for k in ('faces', 'read')})\npages.upload()")
    app = AppTest.from_string(script, default_timeout=120).run()
    app.file_uploader[0].set_value(("talk.mp4", TALK.read_bytes(), "video/mp4")).run()
    button = next(b for b in app.button if "find faces" in b.label)
    assert button.disabled
    app.checkbox[0].check().run()
    next(b for b in app.button if "find faces" in b.label).click().run()
    assert not app.exception and len(app.session_state["clips"][0].scan.people) == 2
    assert app.session_state["names"] == {"0:P1": "Person 1", "0:P2": "Person 2"}


@needs_faces
def test_damaged_upload_is_explained():
    script = f"import sys; sys.path.insert(0, {str(ROOT)!r})\nfrom ui import pages\npages.upload()"
    app = AppTest.from_string(script, default_timeout=60).run()
    app.file_uploader[0].set_value(("bad.mp4", b"nonsense" * 100, "video/mp4")).run()
    app.checkbox[0].check().run()
    next(b for b in app.button if "find faces" in b.label).click().run()
    assert "damaged" in app.error[0].value and not app.session_state["clips"]
