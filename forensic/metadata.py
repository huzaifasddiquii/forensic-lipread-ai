"""Facts about the uploaded file and about how it was processed."""
from datetime import datetime, timezone

import config
from forensic.hashing import sha256_of_file
from pipeline.names import lists as names_lists
from pipeline.transcript_generator import calibration

LIMITATIONS = [
    "Many sounds look the same on the lips. 'Pat', 'bat' and 'mat' cannot be told apart by sight, so a word can be wrong "
    "even when the video is perfect.",
    "Accuracy was measured on short clips with a clear face in good light. Expect more mistakes with small, turned, dark, "
    "blurry or partly covered faces, strong accents, whispering, and any language other than English.",
    "The file information describes the file as it was received. It does not prove that the video is authentic, complete or "
    "unedited, and this system does not look for manipulation or deepfakes.",
    "People are separated by their position in the picture. The system does not know who they are. All names were typed in "
    "by the person who used the app.",
    "Who is speaking is decided from lip movement alone. Chewing, laughing or silent mouthing can look like speech.",
    "Names of people are picked from a fixed list, and from the names typed in by the user, by how well they fit the lips. Typed "
    "names are preferred. Some names look the same on the lips, such as Huzaifa and Hozefa, and then the usual spelling is shown. "
    "Every name is marked as uncertain and must be checked.",
    "Fast speech is read in slow motion. The pictures in between are calculated from the real ones, so words from such parts need an "
    "extra check. The details say which parts were slowed down.",
    "No sound was used at any step, and no text generator corrected or completed the words.",
]


def file_facts(path, info):
    return {"name": info.name, "sha256": sha256_of_file(path), "size_bytes": info.size_bytes, "container": info.container,
            "codec": info.codec, "width": info.width, "height": info.height, "frames_per_second": info.fps,
            "frames": info.frames, "duration_seconds": info.duration, "sound_track_present": info.had_audio,
            "sound_used": False, "warnings": info.warnings}


def processing_facts(engine, mode, device, find_names=False, expected=()):
    kind = "commands" if mode == "commands" else engine
    fit = calibration().get(kind)
    names = (["Auto-AVSR"] if mode == "commands" else config.ENGINES[engine]["models"]) + ["YuNet", "MediaPipe Face Landmarker"]
    return {
        "app": config.APP_NAME, "version": config.VERSION,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": config.ENGINES[engine]["label"], "device": device,
        "reading_mode": "GRID commands (51 allowed words)" if mode == "commands" else "Free English",
        "settings": {"frames_per_second": config.FPS, "mouth_picture": "88 x 88 gray, aligned to a standard face",
                     "mirrored_second_look": engine == "best", "beam": 12 if mode == "commands" else 8,
                     "ctc_weight": config.CTC_WEIGHT, "language_model": "none",
                     **({"slow_motion": "fast or unclear speech is also read slowed down, and the more certain reading is used"} if mode != "commands" else {}),
                     "name_search": f"{len(set().union(*names_lists())):,} first names and surnames" if find_names else "off",
                     **({"names_typed_by_the_user": ", ".join(expected) or "none"} if find_names else {}),
                     **({"flare_weight": config.FLARE_WEIGHT} if engine == "best" and mode == "open" else {})},
        "models": [{"name": n, **config.MODEL_CARDS[n]} for n in names],
        "certainty": None if not fit else {
            "method": "Logistic regression on candidate agreement and lip evidence, tested leave-one-clip-out",
            "tested_on_words": fit["words"], "tested_on_clips": fit["clips"], "labels": fit["labels"],
            "note": "Measured on clear, front-facing clips. On other video the real chance is lower."},
    }
