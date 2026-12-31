"""What the app remembers while one visitor uses it, and the steps that connect the pages with the pipeline."""
import base64
import json
import re
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import streamlit as st

import config
from forensic import metadata, quality_analysis
from pipeline import jobs
from pipeline.preprocessing import Person
from pipeline.transcript_generator import calibration, conversation

COLORS = ["#c8213f", "#0b7a86", "#9a6200", "#6a4fd0"]
# 12 points around the lips and 8 around the opening are enough to draw the mouth over the video
_OUTLINE = [0, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18] + [20, 22, 25, 28, 30, 32, 35, 38]


@dataclass
class Clip:
    path: Path
    file: dict                      # facts for the report
    info: object
    preview: bytes = b""
    scan: object = None
    quality: dict = field(default_factory=dict)


def state():
    s = st.session_state
    if "clips" not in s:
        s.clips, s.names, s.chosen = [], {}, {}
        s.result = s.player = None
        s.saved = []
        s.workdir = tempfile.TemporaryDirectory(prefix="lipread_")
        s.mode, s.engine = "open", "best"
        s.expected, s.find_names, s.allowed, s.problem = "", True, False, None
        s.people, s.was_read, s.prints = [], [], {}
    return s


def reset():
    s = state()
    s.clips, s.names, s.chosen, s.result, s.player, s.people = [], {}, {}, None, None, []
    s.workdir.cleanup()
    s.workdir = tempfile.TemporaryDirectory(prefix="lipread_")


def add_clip(name, data, progress):
    """Keep the original exactly as uploaded, check it, make a small silent copy for the browser and find the faces."""
    folder = Path(state().workdir.name) / uuid.uuid4().hex
    folder.mkdir()
    path = folder / ("original" + Path(name).suffix.lower())
    path.write_bytes(data)
    path.chmod(0o444)
    out = jobs.run("prepare", progress, path=str(path), name=name, folder=str(folder))
    return Clip(path, out["file"], out["info"], (folder / "preview.mp4").read_bytes(), out["scan"], out["quality"])


def set_default_names():
    """Person 1, Person 2 ... counted across all clips. Everyone is chosen at first."""
    s, n = state(), 0
    for i, clip in enumerate(s.clips):
        for p in clip.scan.people:
            n += 1
            s.names.setdefault(f"{i}:{p.id}", f"Person {n}")
            s.chosen.setdefault(f"{i}:{p.id}", clip.quality[p.id]["grade"] != "Poor" or len(clip.scan.people) == 1)


def color_of(name):
    order = list(dict.fromkeys(state().names.values()))
    return COLORS[order.index(name) % len(COLORS)] if name in order else COLORS[0]


def _joined(i, clip):
    """Chosen people of one clip. The same name twice means: this is one person."""
    s, by_name = state(), {}
    for p in clip.scan.people:
        key = f"{i}:{p.id}"
        if s.chosen.get(key):
            by_name.setdefault(s.names[key], []).append(p)
    return [Person(ps[0].id, sorted((t for p in ps for t in p.tracks), key=lambda t: t.start), ps[0].thumb, len(ps) > 1)
            for ps in by_name.values()]


def chosen_keys():
    return [k for k, v in state().chosen.items() if v]


def expected_names():
    """Names the user typed: the people in the video, except 'Person 1', and the names that may be spoken."""
    s = state()
    typed = [n for k, n in s.names.items() if not n.startswith("Person ")] + re.split(r"[,;\n]", s.expected)
    return tuple(dict.fromkeys(n for n in map(str.strip, typed) if n))[:12]


def read(progress):
    s = state()
    look = s.find_names and s.mode != "commands"
    expected = expected_names() if look else ()
    chosen = [_joined(i, c) for i, c in enumerate(s.clips)]

    def step(share, text):                              # show the typed name instead of the internal id
        i = int(text[5:text.index(".")]) - 1 if text.startswith("Clip ") else next(i for i, c in enumerate(chosen) if c)
        for p in chosen[i]:
            text = text.replace(p.id + ":", s.names[f"{i}:{p.id}"] + ":")
        progress(share, text)
    out = jobs.run("read", step, engine=s.engine, mode=s.mode,
                   clips=[(i, s.clips[i].scan, people) for i, people in enumerate(chosen) if people],
                   expected=expected, find_names=look)
    pieces = out["pieces"]
    turns = conversation(pieces)
    s.result = {
        "names": dict(s.names), "turns": turns,
        "clips": [{"file": c.file, "shots": c.scan.shots,
                   "people": [{"id": p.id, "name": s.names[f"{i}:{p.id}"], "read": bool(s.chosen.get(f"{i}:{p.id}")),
                               "quality": c.quality[p.id], "hidden": quality_analysis.hidden_parts(p, c.scan.frames)}
                              for p in c.scan.people]} for i, c in enumerate(s.clips)],
        "processing": metadata.processing_facts(s.engine, s.mode, out["device"], look, expected)}
    s.people, s.was_read = chosen, chosen_keys()
    s.player = player_data(chosen)
    save()


def rename(key, name):
    """Another name for a person in the picture. The words stay as they are."""
    s = state()
    s.names[key] = s.result["names"][key] = name
    i, pid = key.split(":")
    next(p for p in s.result["clips"][int(i)]["people"] if p["id"] == pid)["name"] = name
    s.player = player_data(s.people)
    save()


def player_data(chosen):
    """Everything the transcript player draws, as small whole numbers."""
    s = state()
    seconds = sum(c.scan.duration for c in s.clips)
    step = 1 if seconds < 45 else 2 if seconds < 120 else 4
    clips = []
    for i, (clip, people) in enumerate(zip(s.clips, chosen)):
        w, h, out = clip.scan.width, clip.scan.height, []
        for p in people:
            frames = quality_analysis.person_frames(p)
            boxes, lips = [], []
            for t in range(clip.scan.frames):
                m = frames.get(t) or frames.get(t - 1) or frames.get(t + 1)
                if m is None:
                    boxes.append(None)
                    if t % step == 0:
                        lips.append(None)
                    continue
                x, y, bw, bh = m["box"]
                x, y, bw, bh = x - .06 * bw, y - .12 * bh, bw * 1.12, bh * 1.16
                boxes.append([round(1000 * x / w), round(1000 * y / h), round(1000 * bw / w), round(1000 * bh / h)])
                if t % step == 0:
                    lips.append(((m["lips"][_OUTLINE] - (x, y)) / (bw, bh) * 1000).round().astype(int).ravel().tolist())
            name = s.names[f"{i}:{p.id}"]
            out.append({"id": p.id, "name": name, "color": color_of(name), "boxes": boxes, "lips": lips})
        clips.append({"title": f"Clip {i + 1}: {clip.file['name']}", "seconds": clip.scan.duration, "people": out,
                      "video": "data:video/mp4;base64," + base64.b64encode(clip.preview).decode()})
    names = list(dict.fromkeys(p["name"] for c in clips for p in c["people"]))
    turns = []
    for t in s.result["turns"]:
        name = s.names[f"{t['clip']}:{t['person']}"]
        turns.append({"clip": t["clip"], "pid": t["person"], "name": name, "color": color_of(name), "side": names.index(name) % 2,
                      "start": t["start"], "end": t["end"], "both": t["at_the_same_time"],
                      "words": [{"t": w["text"], "s": w["start"], "e": w["end"], "l": w["label"], "n": bool(w.get("name")),
                                 "a": [a["text"] for a in w["alternatives"]]} for w in t["words"]]})
    fit = calibration().get("commands" if s.mode == "commands" else s.engine) or {}
    return {"clips": clips, "turns": turns, "step": step, "odds": {k: v["right"] for k, v in fit.get("labels", {}).items() if v["words"] >= 10}}


# ---- saved sessions ------------------------------------------------------------------------------------------
def _folder():
    return config.OUTPUTS / "sessions"


def save():
    s = state()
    entry = {"id": Path(s.workdir.name).name, "saved": datetime.now().strftime("%d %b %Y, %H:%M"),
             "title": ", ".join(c["file"]["name"] for c in s.result["clips"]), "result": s.result, "player": s.player}
    if config.SAVE_TO_DISK:
        _folder().mkdir(parents=True, exist_ok=True)
        (_folder() / f"{entry['id']}.json").write_text(json.dumps(entry))
    else:
        s.saved = [e for e in s.saved if e["id"] != entry["id"]][-2:] + [entry]


def saved():
    if config.SAVE_TO_DISK and _folder().exists():
        files = sorted(_folder().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:20]
        return [json.loads(p.read_text()) for p in files]
    return list(reversed(state().saved))


def reopen(entry):
    s = state()
    s.clips, s.result, s.player = [], entry["result"], entry["player"]
