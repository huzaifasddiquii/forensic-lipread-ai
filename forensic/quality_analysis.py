"""How well can each mouth be seen, and when is it moving? Works on the measurements of the first pass."""
import cv2
import numpy as np

import config
from utils.helpers import runs

WINDOW = 6                      # lip movement is averaged over about half a second


def person_frames(person):
    """All measurements of one person: {frame number: measurement}"""
    return {t: m for track in person.tracks for t, m in track.frames.items()}


def lip_activity(frames, total):
    """How fast the lips move in every frame, relative to the size of the face. NaN where no mouth is seen."""
    out = np.full(total, np.nan)
    if not frames:
        return out
    seen = np.array(sorted(frames))
    for a, b in runs(np.isin(np.arange(total), seen) | _short_gaps(seen, total)):
        inside = seen[(seen >= a) & (seen < b)]
        span = np.arange(a, b)
        speed = np.zeros(len(span))
        if len(span) > 2:
            for name, weight in (("open", 1.0), ("tall", 1.0), ("wide", 0.7)):
                values = np.interp(span, inside, [frames[t][name] for t in inside])
                values = np.convolve(np.pad(values, 1, mode="edge"), np.ones(3) / 3, "valid")   # removes point jitter
                speed += weight * np.abs(np.gradient(values))
        padded = np.pad(speed, WINDOW, mode="edge")
        out[a:b] = np.convolve(padded, np.ones(2 * WINDOW + 1) / (2 * WINDOW + 1), "valid")
    return out


def _short_gaps(seen, total, longest=12):
    filled = np.zeros(total, bool)
    for a, b in zip(seen, seen[1:]):
        if 1 < b - a <= longest:
            filled[a + 1:b] = True
    return filled


def speech_threshold(frames):
    """Measured on 31 real clips: silent lips mostly stay below 0.006, talking lips above 0.014.

    Small mouths jump around more because each pixel counts for more, so the limit rises for them.
    """
    return 0.0085 + 0.12 / max(8.0, float(np.median([m["width"] for m in frames.values()])))


def covered_frames(lips):
    """True where a solid object such as a cup or a microphone seems to be in front of the mouth.

    The mouth area is compared with how it usually looks in this clip. In tests with drawn objects this caught cups and
    microphones, but a hand has the color of skin and is often missed. The certainty labels are the second safety net:
    words read from a covered mouth mostly come out as uncertain or unintelligible.
    """
    if len(lips) < 10:
        return np.zeros(len(lips), bool)
    soft = np.stack([cv2.GaussianBlur(f, (0, 0), 3) for f in lips]).astype(np.float32)
    usual = np.median(soft, 0)
    light = (soft * usual).sum((1, 2)) / ((soft * soft).sum((1, 2)) + 1e-6)             # ignore brightness changes
    mouth = np.s_[:, 18:70, 12:76]
    differs = np.abs(soft * light[:, None, None] - usual)[mouth].mean((1, 2)) / (usual[18:70, 12:76].std() + 1e-6)
    out = np.zeros(len(lips), bool)
    for a, b in runs(differs > max(1.2, 1.8 * float(np.median(differs)))):
        if b - a >= 5:
            out[a:b] = True
    return out


def describe(person, total_frames):
    """Plain numbers and a grade for one person."""
    frames = person_frames(person)
    values = list(frames.values())
    first, last = min(frames), max(frames)
    mouth = float(np.median([m["width"] for m in values]))
    turn = float(np.median([m["turn"] for m in values]))
    light = float(np.median([m["light"] for m in values]))
    present = len(frames) / (last - first + 1)
    turned = float(np.mean([m["turn"] > config.MAX_TURN_ANGLE for m in values]))
    reasons = []
    if mouth < config.POOR_MOUTH_PX:
        reasons.append(f"The mouth is only {mouth:.0f} pixels wide. That is too small to read well.")
    elif mouth < config.GOOD_MOUTH_PX:
        reasons.append(f"The mouth is {mouth:.0f} pixels wide. {config.GOOD_MOUTH_PX} or more works best.")
    if turned > 0.25:
        reasons.append(f"The head is turned far to the side in {turned:.0%} of the frames.")
    if light < 40:
        reasons.append("The mouth is very dark.")
    if present < 0.9 and len(person.tracks) == 1:
        reasons.append(f"The face is lost in {1 - present:.0%} of the frames.")
    bad = mouth < config.POOR_MOUTH_PX or turned > 0.6 or light < 20
    return {"grade": "Poor" if bad else "Fair" if reasons else "Good", "reasons": reasons,
            "mouth_pixels": round(mouth, 1), "head_turn_degrees": round(turn, 1), "brightness": round(light, 1),
            "frames_seen": len(frames), "share_of_video": round(len(frames) / max(1, total_frames), 3),
            "first_seen": round(first / config.FPS, 2), "last_seen": round((last + 1) / config.FPS, 2),
            "tracks": len(person.tracks), "grouped_across_shots": person.grouped}


def hidden_parts(person, total_frames):
    """Stretches of at least 0.3 seconds, inside the time this person is on screen, with no usable mouth."""
    frames = person_frames(person)
    first, last = min(frames), max(frames)
    lost = np.zeros(total_frames, bool)
    lost[first:last + 1] = True
    for t, m in frames.items():
        lost[t] = m["turn"] > config.MAX_TURN_ANGLE + 10
    return [(round(a / config.FPS, 2), round(b / config.FPS, 2)) for a, b in runs(lost) if b - a >= 8]
