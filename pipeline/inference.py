"""Second pass: decide when each chosen person speaks, and read those parts."""
import time

import numpy as np

import config
from forensic import quality_analysis as quality
from models.mouth_extractor import cut_mouths
from pipeline import decoder, names, transcript_generator
from utils.helpers import runs
from utils.logging_config import get_logger

log = get_logger("lipread.read")


def speech_parts(track_frames, total):
    """Stretches in which these lips are talking, as (first frame, last frame + 1)."""
    if not track_frames:
        return []
    first, last = min(track_frames), max(track_frames) + 1
    active = quality.lip_activity(track_frames, total)
    talking = np.nan_to_num(active) > quality.speech_threshold(track_frames)
    parts = []
    for a, b in runs(talking):
        if parts and a - parts[-1][1] < 0.6 * config.FPS:       # a short pause inside a sentence
            parts[-1][1] = b
        else:
            parts.append([a, b])
    parts = [p for p in parts if p[1] - p[0] >= 0.35 * config.FPS]
    out = []
    for i, (a, b) in enumerate(parts):                          # lips start moving a little before the first sound
        before = parts[i - 1][1] if i else first - 20
        after = parts[i + 1][0] if i + 1 < len(parts) else last + 20
        a2, b2 = max(first, a - 6, (before + a) // 2), min(last, b + 6, (b + after + 1) // 2)
        out += _split(first if a2 - first < 10 else a2, last if last - b2 < 10 else b2, active)
    return out


def _split(a, b, active):
    """The models can take only a few seconds at once, so cut long speech where the lips move least."""
    longest = int(config.MAX_CHUNK_SECONDS * config.FPS)
    if b - a <= longest:
        return [(a, b)]
    lo, hi = a + longest // 2, min(a + longest, b - 25)
    cut = lo + int(np.nanargmin(np.nan_to_num(active[lo:hi], nan=9.0)))
    return [(a, cut)] + _split(cut, b, active)


def read_part(models, seen, a, b, mode, blind=None, expected=()):
    """Turn what the networks saw in one stretch into words. Returns (words, detail)."""
    enc = models.prepare_decoder(seen)
    candidates, favorites = (decoder.read_commands if mode == "commands" else decoder.read)(models, enc)
    kind = "commands" if mode == "commands" else models.engine
    words = transcript_generator.words_of(candidates, favorites, enc, a, kind) if candidates else []
    found = names.read_names(models, enc, blind, candidates, expected) if blind and words else None
    if found:
        words = names.put_in(words, found, enc, a)
    covered = seen["covered"]
    if covered.any():                                   # never trust words read while the mouth is covered
        for w in words:
            i, j = int(w["start"] * config.FPS) - a, int(np.ceil(w["end"] * config.FPS)) - a
            if covered[max(0, i):j].mean() > 0.3 and w["label"] == "Recognised":
                w["label"] = "Uncertain"
    detail = {"start": round(a / config.FPS, 2), "end": round(b / config.FPS, 2),
              "candidates": [{"text": c["text"], "raw_score": round(c["score"], 3)} for c in candidates[:5]],
              "name": found and {k: found[k] for k in ("name", "others", "replaced", "gain", "typed")},
              "each_model": favorites, "mouth_covered": round(float(covered.mean()), 3)}
    return words, detail


def read_clip(models, scan, people, mode="open", clip=0, progress=lambda share, text: None, expected=(), find_names=True):
    """Read every chosen person of one clip. Returns the pieces, ready for transcript_generator.conversation().

    find_names: look for names of people from the long list and from 'expected', the names typed by the user.
    """
    jobs = [(p, track.frames, a, b) for p in people for track in p.tracks
            for a, b in speech_parts(track.frames, scan.frames)]
    jobs.sort(key=lambda j: j[2])
    pieces, seen, started = [], [], time.time()
    total = sum(b - a for *_, a, b in jobs) or 1
    flare = models.engine == "best" and mode != "commands"              # command mode uses only Auto-AVSR
    rounds = {"look": (0.0, 0.35), "look again": (0.35, 0.35), "decide": (0.7, 0.3)} if flare else {"look": (0.0, 0.6), "decide": (0.6, 0.4)}

    def each(name, what):
        """Goes through all stretches and reports how far it is."""
        (start, size), done = rounds[name], 0
        for n, (person, frames, a, b) in enumerate(jobs):
            progress(start + size * done / total, f"{person.id}: {what} {a / config.FPS:.1f} to {b / config.FPS:.1f} seconds")
            yield n, person, frames, a, b
            done += b - a

    # One network after the other instead of one stretch after the other, so they never have to be in memory together.
    for n, person, frames, a, b in each("look", "watching the lips,"):
        lips, _ = cut_mouths(frames, range(a, b))
        seen.append({**models.look_avsr(lips), "covered": quality.covered_frames(lips)})
    models.done_with("avsr_encoder")
    if flare:
        for n, person, frames, a, b in each("look again", "second model,"):
            seen[n]["flare"] = models.look_flare(*cut_mouths(frames, range(a, b)))
        models.done_with("flare_encoder")
    blind = names.Blind(models) if find_names and mode != "commands" and jobs else None
    for n, person, frames, a, b in each("decide", "choosing the words,"):
        words, detail = read_part(models, seen[n], a, b, mode, blind, expected)
        pieces.append({"clip": clip, "person": person.id, "start": round(a / config.FPS, 2),
                       "end": round(b / config.FPS, 2), "words": words, "detail": detail})
        seen[n] = None
    models.done_with("avsr_prepare", "avsr_step", "flare_decoder")
    progress(1.0, "Done")
    log.info("read %.1f seconds of speech in %.1f seconds", total / config.FPS, time.time() - started)
    return pieces
