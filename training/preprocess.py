"""Turn each speaker's zip into one array of mouth pictures plus the sentences.

    python preprocess.py --preset starter --delete-zips

Makes data/processed/s3_frames.npy (clips, 75, 50, 100) and s3_info.json for every speaker.
Speakers that are already done are skipped, so you can stop and start again.
"""
import argparse
import json
import multiprocessing
import os
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

import config
from download import get_face_model, get_zip, processed
from text import VOCAB, read_align, sentence_from_name

VIDEO_TYPES = {".mpg", ".mpeg", ".mp4", ".avi", ".mov"}
MIN_FRAMES = 60         # a full GRID clip has 75 frames, a shorter one is cut off


def crop_one(path):
    from mouth import video_to_mouths
    try:
        mouths = video_to_mouths(path)
    except Exception as e:      # a few GRID videos are damaged: skip and report them, don't stop the whole run
        return path, None, f"{type(e).__name__}: {e}"
    if len(mouths) < MIN_FRAMES:
        return path, None, f"only {len(mouths)} frames"
    return path, mouths, None


def load_alignments():
    """{'s1/bbaf2n': 'bin blue at f two now', ...} for every speaker."""
    folder = config.DATA / "alignments"
    if not folder.exists():
        tmp = folder.with_name("alignments_tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(get_zip("alignments.zip")) as z:
            z.extractall(tmp)
        tmp.rename(folder)
    return {f"{p.parent.name}/{p.stem}": p for p in folder.rglob("*.align")}


def run_speaker(speaker, aligns, pool, limit=None, keep_examples=0):
    start, zip_path = time.time(), config.RAW / f"s{speaker}.zip"
    skipped, clips, no_align = [], [], 0
    with tempfile.TemporaryDirectory(dir=config.DATA) as tmp:
        with zipfile.ZipFile(zip_path) as z:
            names = sorted(n for n in z.namelist() if Path(n).suffix.lower() in VIDEO_TYPES
                           and not Path(n).name.startswith("."))
            paths = [z.extract(n, tmp) for n in names[:limit]]
        if not paths:
            raise SystemExit(f"No videos found inside {zip_path}")
        for path, mouths, problem in pool.imap(crop_one, paths, chunksize=4):
            name = Path(path).stem
            align = aligns.get(f"s{speaker}/{name}")
            sentence = read_align(align) if align else sentence_from_name(name)
            if problem or not sentence or set(sentence) - set(VOCAB):
                skipped.append(f"{name}: {problem or 'no usable sentence'}")
                continue
            no_align += align is None
            clips.append((name, sentence, mouths))
            if len(clips) <= keep_examples:
                config.EXAMPLES.mkdir(exist_ok=True)
                shutil.copy(path, config.EXAMPLES / f"s{speaker}_{name}{Path(path).suffix}")
            if len(clips) % 250 == 0:
                print(f"  s{speaker}: {len(clips)} clips", flush=True)
    if not clips:
        raise SystemExit(f"Every clip of speaker {speaker} failed. First problem: {skipped[0]}")

    longest = max(len(m) for _, _, m in clips)
    frames = np.zeros((len(clips), longest, config.MOUTH_H, config.MOUTH_W), np.uint8)
    for i, (_, _, m) in enumerate(clips):
        frames[i, :len(m)] = m
    np.save(config.PROCESSED / f"s{speaker}_frames.npy", frames)
    info = [{"name": n, "text": t, "frames": len(m)} for n, t, m in clips]
    # the info file is written last: if it exists, the speaker is complete
    (config.PROCESSED / f"s{speaker}_info.json").write_text(json.dumps(info))
    odd = sum(sentence_from_name(n) not in (None, t) for n, t, _ in clips)
    print(f"s{speaker}: {len(clips)} clips saved, {len(skipped)} skipped, "
          f"{no_align} had no alignment file (sentence taken from the file name), "
          f"{odd} differ from the file name, {time.time() - start:.0f}s", flush=True)
    for line in skipped[:5]:
        print("   skipped", line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=config.PRESETS, default="starter")
    ap.add_argument("--speakers", type=int, nargs="+")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, help="only the first N clips per speaker, for a quick try. "
                    "Delete data/processed before the real run")
    ap.add_argument("--delete-zips", action="store_true", help="delete each zip once it is done")
    args = ap.parse_args()

    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    get_face_model()
    aligns = load_alignments()
    test = config.PRESETS[args.preset]["test"]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for s in args.speakers or config.speakers_of(args.preset):
            if processed(s):
                print(f"s{s}: already done")
                continue
            get_zip(f"s{s}.zip")
            run_speaker(s, aligns, pool, args.limit, keep_examples=3 if s in test else 0)
            if args.delete_zips:
                (config.RAW / f"s{s}.zip").unlink()


if __name__ == "__main__":
    main()
