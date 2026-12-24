"""What the app remembers while one visitor uses it, and the steps that connect the pages with the pipeline."""
import base64
import json
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st

import config
from forensic import metadata, quality_analysis
from models.visual_speech_model import LipReadingModels
from pipeline import video_loader
from pipeline.inference import read_clip
from pipeline.preprocessing import Person, scan_clip
from pipeline.transcript_generator import calibration, conversation
from utils.downloads import missing, path_of
from utils.validation import check_video

COLORS = ["#d28e05", "#338ced", "#00a888", "#9887ef"]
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
    return s


def reset():
    s = state()
    s.clips, s.names, s.chosen, s.result, s.player = [], {}, {}, None, None
    s.workdir.cleanup()
    s.workdir = tempfile.TemporaryDirectory(prefix="lipread_")


def add_clip(name, data):
    """Keep the original exactly as uploaded, check it, and make a small silent copy for the browser."""
    folder = Path(state().workdir.name) / uuid.uuid4().hex
    folder.mkdir()
    path = folder / ("original" + Path(name).suffix.lower())
    path.write_bytes(data)
    info = check_video(path, name)
    path.chmod(0o444)
    preview = video_loader.preview_mp4(path, folder / "preview.mp4").read_bytes()
    return Clip(path, metadata.file_facts(path, info), info, preview)


def scan(clip, progress):
    clip.scan = scan_clip(clip.path, progress, round(clip.info.duration * config.FPS))
    clip.quality = {p.id: quality_analysis.describe(p, clip.scan.frames) for p in clip.scan.people}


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


@st.cache_resource(max_entries=1, show_spinner="Loading the lip-reading models")
def _models(engine):
    return LipReadingModels(engine)


def models(engine, progress):
    keys = config.ENGINES[engine]["files"]
    todo = missing(keys)
    whole = sum(config.FILES[k].megabytes for k in todo) or 1
    before = 0
    for k in todo:
        size = config.FILES[k].megabytes
        path_of(k, lambda have, total, b=before, z=size: progress(min(1.0, (b + have / max(total, 1) * z) / whole),
                                                                  f"Downloading models, {b + have / 1e6:.0f} of {whole} MB. This happens only once."))
        before += size
    return _models(engine)


def _joined(i, clip):
    """Chosen people of one clip. The same name twice means: this is one person."""
    s, by_name = state(), {}
    for p in clip.scan.people:
        key = f"{i}:{p.id}"
        if s.chosen.get(key):
            by_name.setdefault(s.names[key], []).append(p)
    return [Person(ps[0].id, sorted((t for p in ps for t in p.tracks), key=lambda t: t.start), ps[0].thumb, len(ps) > 1)
            for ps in by_name.values()]


def read(progress):
    s = state()
    net = models(s.engine, progress)
    chosen = [_joined(i, c) for i, c in enumerate(s.clips)]
    pieces, busy = [], [i for i, c in enumerate(chosen) if c]
    for k, i in enumerate(busy):
        head = f"Clip {i + 1}. " if len(s.clips) > 1 else ""

        def step(share, text, k=k, i=i, head=head):
            for p in chosen[i]:                         # show the typed name instead of the internal id
                text = text.replace(p.id + ":", s.names[f"{i}:{p.id}"] + ":")
            progress((k + share) / len(busy), head + text)
        pieces += read_clip(net, s.clips[i].scan, chosen[i], s.mode, i, step)
    turns = conversation(pieces)
    s.result = {
        "names": dict(s.names), "turns": turns,
        "clips": [{"file": c.file, "shots": c.scan.shots,
                   "people": [{"id": p.id, "name": s.names[f"{i}:{p.id}"], "read": bool(s.chosen.get(f"{i}:{p.id}")),
                               "quality": c.quality[p.id], "hidden": quality_analysis.hidden_parts(p, c.scan.frames)}
                              for p in c.scan.people]} for i, c in enumerate(s.clips)],
        "processing": metadata.processing_facts(s.engine, s.mode, net.device)}
    s.player = player_data(chosen)
    return s.result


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
                      "words": [{"t": w["text"], "s": w["start"], "e": w["end"], "l": w["label"],
                                 "a": [a["text"] for a in w["alternatives"]]} for w in t["words"]]})
    fit = calibration().get("commands" if s.mode == "commands" else s.engine) or {}
    return {"clips": clips, "turns": turns, "step": step, "odds": {k: v["right"] for k, v in fit.get("labels", {}).items() if v["words"] >= 10}}


def activity(clip):
    """Lip movement over time for the chart: {person id: (seconds, value, limit)}"""
    out = {}
    for p in clip.scan.people:
        frames = quality_analysis.person_frames(p)
        a = quality_analysis.lip_activity(frames, clip.scan.frames)
        out[p.id] = (np.arange(clip.scan.frames) / config.FPS, a / quality_analysis.speech_threshold(frames))
    return out


# ---- saved sessions ------------------------------------------------------------------------------------------
def _folder():
    return config.OUTPUTS / "sessions"


def save():
    s = state()
    entry = {"id": uuid.uuid4().hex[:8], "saved": datetime.now().strftime("%d %b %Y, %H:%M"),
             "title": ", ".join(c["file"]["name"] for c in s.result["clips"]), "result": s.result, "player": s.player}
    if config.SAVE_TO_DISK:
        _folder().mkdir(parents=True, exist_ok=True)
        (_folder() / f"{entry['id']}.json").write_text(json.dumps(entry))
    else:
        s.saved.append(entry)


def saved():
    if config.SAVE_TO_DISK and _folder().exists():
        files = sorted(_folder().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:20]
        return [json.loads(p.read_text()) for p in files]
    return list(reversed(state().saved))


def reopen(entry):
    s = state()
    s.clips, s.result, s.player = [], entry["result"], entry["player"]
