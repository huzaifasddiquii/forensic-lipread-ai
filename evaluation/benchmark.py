"""How much worse does reading get when the video is worse? Spoils good clips on purpose and measures again.

    python -m evaluation.benchmark labels.csv --out outputs/benchmark
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg

from evaluation.evaluate import rows_of, run_one, summary
from models.visual_speech_model import LipReadingModels

CONDITIONS = {
    "Original": None,
    "Half the size": "scale=iw/2:-2",
    "A third of the size": "scale=iw/3:-2",
    "Blurry": "gblur=sigma=2.2",
    "Dark": "eq=brightness=-0.32:contrast=0.7",
    "12 pictures per second": "fps=12",
    "Strong compression": "",
}


def spoil(source, out, filters, quality):
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-nostdin", "-loglevel", "error", "-i", source, "-an"]
    if filters:
        cmd += ["-vf", filters]
    subprocess.run(cmd + ["-c:v", "libx264", "-crf", str(quality), "-pix_fmt", "yuv420p", str(out)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--engine", default="fast")
    ap.add_argument("--set", help="only clips of this set")
    ap.add_argument("--out", default="outputs/benchmark")
    args = ap.parse_args()
    rows = [r for r in rows_of(args.labels) if (r.get("mode") or "open") == "open" and (not args.set or r["set"] == args.set)]
    models, report = LipReadingModels(args.engine), {}
    for name, filters in CONDITIONS.items():
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            for i, row in enumerate(rows):
                file = row["file"]
                if filters is not None:
                    file = str(Path(tmp) / f"{i}.mp4")
                    spoil(row["file"], file, filters, 40 if name == "Strong compression" else 18)
                results.append(run_one(models, {**row, "file": file}))
        s = summary(results)
        report[name] = {k: s[k] for k in ("clips", "words", "wer", "wer_95_percent_range", "cer",
                                          "seconds_needed_per_second_of_video")}
        report[name]["no_face_found"] = sum(not r["words"] for r in results)
        print(name, report[name], flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps({"engine": args.engine, "conditions": report}, indent=2))


if __name__ == "__main__":
    main()
