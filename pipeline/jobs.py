"""Runs the heavy steps in a helper process.

Finding faces and reading lips need far more memory than the web pages. In their own process, all of it goes back to
the server the moment a step is done, and if a step ever fails, the visitor sees a message instead of a dead app.
Only one step runs at a time, for all visitors together: a small server has room for one.
"""
import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import config
from utils.logging_config import get_logger

log = get_logger("lipread.jobs")
_turn = threading.Semaphore(1)


def run(step, progress=lambda share, text: None, **values):
    """Run one step of pipeline/worker.py and return its answer. Errors made for the visitor are raised here again."""
    while not _turn.acquire(timeout=1):
        progress(0.0, "Another video is being worked on. Yours starts right after it.")
    try:
        with tempfile.TemporaryDirectory(prefix="lipread_job_") as folder:
            return _run(step, values, progress, Path(folder))
    finally:
        _turn.release()


def _run(step, values, progress, folder):
    task, answer = folder / "task.pickle", folder / "answer.pickle"
    task.write_bytes(pickle.dumps((step, values), pickle.HIGHEST_PROTOCOL))
    # The two MALLOC settings make Linux take freed memory back at once. That alone saves 500 MB while reading.
    env = {**os.environ, "PYTHONUTF8": "1", "MALLOC_ARENA_MAX": "2", "MALLOC_MMAP_THRESHOLD_": "65536"}
    proc = subprocess.Popen([sys.executable, "-m", "pipeline.worker", str(task), str(answer)], cwd=config.ROOT, env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                            start_new_session=os.name == "posix")
    try:
        for line in proc.stdout:
            if line.startswith("@"):
                progress(*json.loads(line[1:]))         # Streamlit leaves here when the visitor stops or closes the page
        code = proc.wait()
    finally:
        _stop(proc)
    if not answer.exists():
        log.error("%s was stopped, exit code %s", step, code)
        raise (MemoryError if code in (-signal.SIGABRT, -9, 134, 137) else RuntimeError)(step)
    out = pickle.loads(answer.read_bytes())
    if isinstance(out, Exception):
        raise out
    return out


def _stop(proc):
    """End the helper and the ffmpeg it may have started."""
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError):
        pass
    proc.stdout.close()
    proc.wait()
