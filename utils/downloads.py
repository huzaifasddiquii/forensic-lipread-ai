"""Downloads the model files once and checks each one with its SHA-256 fingerprint."""
import hashlib
import threading
import time
import urllib.error
import urllib.request

import config
from utils.logging_config import get_logger

log = get_logger("lipread.models")
_lock = threading.Lock()


class ModelDownloadError(RuntimeError):
    pass


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url, part, on_bytes, tries=6):
    """Download to a .part file, so a dropped connection continues from where it stopped."""
    error = None
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "forensic-lipread-ai"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                resumed = r.status == 206
                have = have if resumed else 0
                total = have + int(r.headers.get("Content-Length") or 0)
                with open(part, "ab" if resumed else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        on_bytes(have, total)
            if have >= total:
                return
            error = f"connection closed at {have} of {total} bytes"
        except urllib.error.HTTPError as e:
            if e.code == 416:
                part.unlink(missing_ok=True)
            elif e.code in (401, 403, 404):
                raise ModelDownloadError(f"The server answered {e.code} for {part.stem}") from e
            error = e
        except OSError as e:
            error = e
        log.warning("%s: %s, trying again", part.stem, error)
        time.sleep(2 * (attempt + 1))
    raise ModelDownloadError(f"Could not download {part.stem}: {error}")


def path_of(key, on_progress=None):
    """The local path of a model file, downloading it first if needed."""
    spec = config.FILES[key]
    path = config.WEIGHTS / spec.filename
    if path.exists():
        return path
    with _lock:                                     # two visitors must not download the same file twice
        if path.exists():
            return path
        config.WEIGHTS.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        log.info("downloading %s (%d MB)", spec.filename, spec.megabytes)
        _fetch(spec.url, part, on_progress or (lambda have, total: None))
        if sha256_of(part) != spec.sha256:
            part.unlink()
            raise ModelDownloadError(f"{spec.filename} does not match its fingerprint, so it was deleted")
        part.replace(path)
    return path


def missing(keys):
    return [k for k in keys if not (config.WEIGHTS / config.FILES[k].filename).exists()]
