"""The helper process that does the heavy work. It is started by pipeline/jobs.py, never by hand.

    python -m pipeline.worker task.pickle answer.pickle
"""
import json
import pickle
import sys
import threading
import time
from pathlib import Path

_print, _latest = threading.Lock(), [0.0, "Starting"]


def report(share, text):
    """One line for the app. A line that starts with @ is progress, everything else is ignored."""
    _latest[:] = [float(share), text]
    with _print:
        print("@" + json.dumps(_latest), flush=True)


def _keep_talking():
    """Repeat the last line every second, so the app notices quickly when the visitor has left."""
    while True:
        time.sleep(1)
        report(*_latest)


def prepare(path, name, folder):
    """Check a video, make the silent preview, find the faces."""
    import config
    from forensic import metadata, quality_analysis
    from pipeline.preprocessing import scan_clip
    from pipeline.video_loader import preview_mp4
    from utils.validation import check_video
    path, folder = Path(path), Path(folder)
    preview = folder / "preview.mp4"
    report(0, "Opening the video")
    info = check_video(path, name)
    facts = metadata.file_facts(path, info)
    scan = scan_clip(path, report, round(info.duration * config.FPS), preview, folder / "faces.bin")
    if not preview.exists() or not preview.stat().st_size:
        preview_mp4(path, preview, turn=scan.turned)
    if scan.turned:
        facts["warnings"] = [*facts["warnings"], "The picture was " + ("upside down" if scan.turned == 180 else "lying on its side") +
                             ". It was turned upright for the reading. The original file was not changed."]
    return {"info": info, "file": facts, "scan": scan,
            "quality": {p.id: quality_analysis.describe(p, scan.frames) for p in scan.people}}


def read(engine, mode, clips, expected=(), find_names=True):
    """Read the chosen people of every clip. clips: [(clip number, scan, people)]"""
    import config
    from models.visual_speech_model import LipReadingModels
    from pipeline.inference import read_clip
    from utils.downloads import missing, path_of
    keys = config.ENGINES[engine]["files"]
    todo, before = missing(keys), 0
    whole = sum(config.FILES[k].megabytes for k in todo) or 1
    for k in todo:
        path_of(k, lambda have, total, b=before: report(min(1.0, (b + have / 1e6) / whole),
                                                        f"Downloading models, {b + have / 1e6:.0f} of {whole} MB. This happens only once."))
        before += config.FILES[k].megabytes
    net, pieces = LipReadingModels(engine, keep=False), []
    for n, (i, scan, people) in enumerate(clips):
        head = f"Clip {i + 1}. " if len(clips) > 1 else ""
        pieces += read_clip(net, scan, people, mode, i, lambda share, text, n=n, h=head: report((n + share) / len(clips), h + text),
                            expected, find_names)
    return {"pieces": pieces, "device": net.device}


def main(task, answer):
    try:                                        # if the server runs out of memory, stop this process and not the app
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass
    import cv2

    import config
    from utils.downloads import ModelDownloadError
    from utils.logging_config import get_logger
    from utils.validation import VideoProblem
    cv2.setNumThreads(config.VIDEO_THREADS)
    step, values = pickle.loads(Path(task).read_bytes())
    threading.Thread(target=_keep_talking, daemon=True).start()
    try:
        out = {"prepare": prepare, "read": read}[step](**values)
    except (VideoProblem, ModelDownloadError, MemoryError) as e:
        out = type(e)(str(e))
    except Exception as e:
        get_logger("lipread.worker").exception("%s failed", step)
        full = any(x in str(e).lower() for x in ("bad_alloc", "bad allocation", "failed to allocate", "insufficient memory"))
        out = MemoryError(step) if full else RuntimeError(step)
    part = Path(answer).with_suffix(".part")
    part.write_bytes(pickle.dumps(out, pickle.HIGHEST_PROTOCOL))
    part.replace(answer)


if __name__ == "__main__":
    main(*sys.argv[1:])
