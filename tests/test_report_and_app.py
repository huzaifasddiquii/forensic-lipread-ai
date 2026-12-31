"""Exports and the app itself."""
import csv
import io
import json

import pytest
from conftest import ROOT, TALK, needs_faces, needs_models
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


APP = str(ROOT / "app.py")


def button(app, text):
    return next(b for b in app.button if text in b.label)


def test_the_app_opens_with_one_thing_to_do():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception and app.title[0].value == "Read lips from a silent video"
    assert any(config.DISCLAIMER in str(h.proto) for h in app.get("html"))
    assert button(app, "Read the lips").disabled


def test_dark_mode_is_a_switch():
    app = AppTest.from_file(APP, default_timeout=60).run()
    marks = lambda: [m for m in ("light-mode", "dark-mode") if any(f'class="{m}"' in str(h.proto).replace("\\", "") for h in app.get("html"))]      # noqa: E731
    assert marks() == ["light-mode"]
    next(t for t in app.toggle if t.label == "Dark mode").set_value(True).run()
    assert not app.exception and marks() == ["dark-mode"]


@needs_faces
def test_permission_is_needed_and_a_damaged_video_is_explained():
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.file_uploader[0].set_value(("bad.mp4", b"nonsense" * 100, "video/mp4")).run()
    button(app, "Read the lips").click().run()
    assert "Tick the box" in app.warning[0].value and not app.session_state["clips"]
    app.checkbox[0].check()
    button(app, "Read the lips").click().run()
    assert not app.exception and "damaged" in app.error[0].value and not app.session_state["clips"]
    assert app.title[0].value == "Read lips from a silent video"                # ready for the next try


@needs_models
def test_from_upload_to_result():
    app = AppTest.from_file(APP, default_timeout=400).run()
    app.file_uploader[0].set_value(("talk.mp4", TALK.read_bytes(), "video/mp4")).run()
    app.checkbox[0].check()
    app.text_input[0].set_value("Huzaifa Siddiqui")
    button(app, "Read the lips").click().run()
    assert not app.exception and app.title[0].value == "What the lips say"
    r = app.session_state["result"]
    assert r["turns"] and app.session_state["names"] == {"0:P1": "Person 1", "0:P2": "Person 2"}
    assert app.session_state["expected"] == "Huzaifa Siddiqui"
    next(t for t in app.text_input if t.value == "Person 1").set_value("Asha").run()
    assert not app.exception and app.session_state["result"]["names"]["0:P1"] == "Asha"
    assert "Asha" in json.dumps(app.session_state["player"], default=str)
    button(app, "New video").click().run()
    assert app.title[0].value == "Read lips from a silent video" and not app.session_state["clips"]
