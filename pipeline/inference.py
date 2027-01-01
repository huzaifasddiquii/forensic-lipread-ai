"""Second pass: decide when each chosen person speaks, and read those parts."""
import time

import numpy as np

import config
from forensic import quality_analysis as quality
from models.mouth_extractor import cut_mouths
from pipeline import decoder, names, slow_motion, transcript_generator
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


def finish(models, seen, enc, candidates, favorites, a, b, mode, finder=None, slower=1.0):
    """From the candidates of one stretch to labeled words in real time. Returns (words, detail)."""
    kind = "commands" if mode == "commands" else models.engine
    words = transcript_generator.words_of(candidates, favorites, enc, 0, kind) if candidates else []
    found = names.read_names(finder, enc, candidates) if finder and words else None
    if found:
        words = names.put_in(words, found, enc, 0)
    covered = seen["covered"]
    for w in words:
        if covered.any():                               # never trust words read while the mouth is covered
            i, j = int(w["start"] * config.FPS), int(np.ceil(w["end"] * config.FPS))
            if covered[max(0, i):j].mean() > 0.3 and w["label"] == "Recognised":
                w["label"] = "Uncertain"
        w["start"], w["end"] = (round(a / config.FPS + w[k] / slower, 2) for k in ("start", "end"))
    detail = {"start": round(a / config.FPS, 2), "end": round(b / config.FPS, 2), "slow_motion": slower,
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
    pieces, started = {}, time.time()
    flare = models.engine == "best" and mode != "commands"              # command mode uses only Auto-AVSR

    def each(numbers, what, start, size):
        """Goes through some of the stretches and reports how far it is."""
        total, done = sum(jobs[n][3] - jobs[n][2] for n in numbers) or 1, 0
        for n in numbers:
            person, frames, a, b = jobs[n]
            progress(start + size * done / total, f"{person.id}: {what} {a / config.FPS:.1f} to {b / config.FPS:.1f} seconds")
            yield n, frames, a, b
            done += b - a

    def watch(numbers, slower, start, size):
        """What the networks see. One network after the other instead of one stretch after the other, so they never have to be in memory together."""
        seen, slow = {}, " in slow motion," if slower else ","
        share = size / 2 if flare else size
        for n, frames, a, b in each(numbers, "watching the lips" + slow, start, share):
            lips, _ = _pictures(frames, a, b, slower.get(n, 1.0))
            seen[n] = {**models.look_avsr(lips), "covered": quality.covered_frames(lips)}
        models.done_with("avsr_encoder")
        if flare:
            for n, frames, a, b in each(numbers, "second model" + slow, start + share, share):
                seen[n]["flare"] = models.look_flare(*_pictures(frames, a, b, slower.get(n, 1.0)))
            models.done_with("flare_encoder")
        return seen

    def write(numbers, seen, slower, start, size):
        """Chooses the words. Returns {number: how many times slower to try next} for stretches that need slow motion."""
        again = {}
        for n, frames, a, b in each(numbers, "choosing the words,", start, size):
            now, enc = slower.get(n, 1.0), models.prepare_decoder(seen[n])
            candidates, favorites = (decoder.read_commands if mode == "commands" else decoder.read)(models, enc)
            certain = slow_motion.certainty(candidates, enc["ctc"])
            step = slow_motion.next_step(now, candidates, certain, len(enc["ctc"][0])) if mode != "commands" else None
            if n not in best or certain > best[n][0]:
                best[n] = certain, seen[n], candidates, favorites, now
            if step:
                again[n] = step
                continue
            _, chosen, candidates, favorites, now_best = best.pop(n)
            enc = enc if chosen is seen[n] else models.prepare_decoder(chosen)
            words, detail = finish(models, chosen, enc, candidates, favorites, a, b, mode, finder, now_best)
            pieces[n] = {"clip": clip, "person": jobs[n][0].id, "start": round(a / config.FPS, 2), "end": round(b / config.FPS, 2), "words": words, "detail": detail}
            seen[n] = None
        models.done_with("avsr_prepare", "avsr_step", "flare_decoder")
        return again

    everything, best = list(range(len(jobs))), {}
    seen = watch(everything, {}, 0.0, 0.5)
    finder = names.Finder(models, expected) if find_names and mode != "commands" and jobs else None
    slower, slow = write(everything, seen, {}, 0.5, 0.2), 0
    for start, size in ((0.7, 0.2), (0.9, 0.1)):
        slow = max(slow, len(slower))
        if slower:
            numbers = list(slower)
            slower = write(numbers, watch(numbers, slower, start, size * 0.7), slower, start + size * 0.7, size * 0.3)
    progress(1.0, "Done")
    log.info("read %.1f seconds of speech in %.1f seconds, %d of %d stretches also in slow motion",
             sum(b - a for *_, a, b in jobs) / config.FPS, time.time() - started, slow, len(jobs))
    return [pieces[n] for n in everything]


def _pictures(frames, a, b, slower):
    """(lips, faces) of one stretch, stretched if it is read in slow motion"""
    pictures = cut_mouths(frames, range(a, b))
    return pictures if slower == 1 else tuple(slow_motion.slowed(p, slower) for p in pictures)
