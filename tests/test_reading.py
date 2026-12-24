"""Decoding, labels and the conversation."""
import itertools

import numpy as np
import pytest
from conftest import GRID, TALK, needs_models

from evaluation.metrics import alignment, cer, tidy, wer
from models.visual_speech_model import AVSR_EOS, AVSR_TOKENS, LipReadingModels
from pipeline import decoder, transcript_generator as tg
from pipeline.inference import read_clip
from pipeline.preprocessing import scan_clip


def fake_ctc(frames=5, vocab=len(AVSR_TOKENS), seed=0):
    x = np.random.default_rng(seed).normal(size=(frames, vocab)) * 3
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def test_ctc_score_equals_adding_up_every_possible_timing():
    x = fake_ctc(5)[:, :4]
    x = x - np.log(np.exp(x).sum(1, keepdims=True))
    for target in ([1], [1, 2], [2, 2], [3, 1, 3]):
        total = -np.inf
        for path in itertools.product(range(4), repeat=5):
            if [k for k, _ in itertools.groupby(path) if k] == target:
                total = np.logaddexp(total, sum(x[t, k] for t, k in enumerate(path)))
        assert decoder.ctc_score(x, target) == pytest.approx(total)


def test_prefix_score_ends_at_the_full_score():
    x, target = fake_ctc(12), [7, 7, 40]
    c = decoder.CtcPrefix(x)
    r, _ = c.start()
    for n, k in enumerate(target):
        _, new = c.extend(n, target[n - 1] if n else AVSR_EOS, np.array([k, 9]), r)
        r = new[:, :, 0]
    score, _ = c.extend(3, target[-1], np.array([AVSR_EOS]), r)
    assert score[0] == pytest.approx(decoder.ctc_score(x, target))


def test_word_times_are_in_order_and_inside_the_clip():
    enc = {"ctc": [fake_ctc(60)]}
    times = decoder.word_times(enc, "this is a test")
    assert len(times) == 4 and all(0 <= a < b <= 60 for a, b, _ in times)
    assert all(x[1] <= y[0] + 1e-6 for x, y in zip(times, times[1:]))


def test_error_rates():
    assert tidy("Texting: has a 100% OPEN rate!") == "texting has a one hundred percent open rate"
    assert tidy("58-page") == "fifty eight page"
    assert wer(["a b c d"], ["a x c"]) == 0.5 and wer(["a b"], ["a b"]) == 0 and cer(["abcd"], ["abxd"]) == 0.25
    assert alignment(["a", "b"], ["b"]) == [(0, None), (1, 0)]


def word(text, start, label="Recognised"):
    return {"text": text, "start": start, "end": start + .3, "label": label, "chance": .9, "alternatives": []}


def piece(person, start, *words):
    return {"clip": 0, "person": person, "start": start, "end": start + 2, "words": list(words), "detail": {}}


def test_conversation_order_and_joining():
    turns = tg.conversation([piece("P2", 3, word("fine", 3.1)), piece("P1", 0, word("how", .1)), piece("P1", .5, word("are", .6)),
                             piece("P1", 6, word("good", 6.2))])
    assert [(t["person"], tg.plain(t["words"])) for t in turns] == [("P1", "how are"), ("P2", "fine"), ("P1", "good")]
    assert not any(t["at_the_same_time"] for t in turns)


def test_unclear_words_are_never_printed_as_read():
    text = tg.plain([word("yes", 0), word("maybe", 1, "Uncertain"), word("secret", 2, "Unintelligible")])
    assert text == "yes maybe(?) [unclear]"


def test_weak_evidence_is_never_called_recognised():
    if not tg.calibration():
        pytest.skip("not calibrated")
    for kind in tg.calibration():
        weak, strong = (tg.chance_right(f, kind) for f in (tg.features(.4, 0, -4), tg.features(.99, 1, -.05)))
        assert weak < strong
        assert tg.label_of(strong, kind, tg.features(.99, 1, -.05)) == "Recognised"
        assert tg.label_of(weak, kind, tg.features(.4, 0, -4)) != "Recognised"
        assert tg.label_of(.99, kind, tg.features(.6, 1, 0)) == "Uncertain"     # a rival such as p against b is still open


def test_command_mode_knows_exactly_51_words():
    assert len({w for words in decoder.GRID for w in words}) == 51


@needs_models
def test_split_decoder_gives_identical_numbers(models):
    import onnxruntime as ort

    from utils.downloads import path_of
    lips = np.random.default_rng(0).integers(0, 255, (12, 88, 88), np.uint8)
    memory = models.net["avsr_encoder"].run(None, {"video": ((lips.astype(np.float32) / 255 - .421) / .165)[None, None]})[0].reshape(1, 12, 768)
    ys = np.array([[AVSR_EOS, 5, 100], [AVSR_EOS, 9, 3]])
    whole = ort.InferenceSession(str(path_of("avsr_decoder"))).run(None, {"ys": ys, "memory": np.repeat(memory, 2, 0)})[0]
    split = models.next_avsr(ys, models.prepare_decoder(models.look_avsr(lips))["avsr"][:1])
    assert np.abs(whole - split).max() < 1e-4


@needs_models
def test_reads_a_real_clip(models):
    scan = scan_clip(GRID)
    for mode in ("open", "commands"):
        turns = tg.conversation(read_clip(models, scan, scan.people, mode))
        assert wer(["lay red with p nine again"], [tg.plain(turns[0]["words"], mark=False)]) <= 1 / 6


@needs_models
def test_reads_a_conversation(models, talk_scan):
    turns = tg.conversation(read_clip(models, talk_scan, talk_scan.people, "commands"))
    assert [t["person"] for t in turns] == ["P1", "P2", "P1"]
    truth = ["place white in j three please", "lay red with p nine again", "set white with p two soon"]
    assert wer(truth, [tg.plain(t["words"], mark=False) for t in turns]) <= 2 / 18
    wrong = [w for t, line in zip(turns, truth) for w, right in zip(t["words"], line.split()) if w["text"] != right]
    assert all(w["label"] != "Recognised" for w in wrong)           # "b" read instead of "p" must not look certain
    assert TALK.exists() and isinstance(models, LipReadingModels)
