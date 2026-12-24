"""Download only the GRID speakers you need from Zenodo (about 0.4 GB per speaker).

    python download.py --preset starter
    python download.py --speakers 1 3 4
"""
import argparse
import hashlib
import time
import urllib.error
import urllib.request
import zipfile

import config


def fetch(url, dest, tries=8):
    """Download to a .part file first, so a broken download continues from where it stopped."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "grid-lip-reading-student-project"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                resumed = r.status == 206           # 200 means the server is sending it all again
                have = have if resumed else 0
                total = have + int(r.headers.get("Content-Length") or 0)
                shown = time.time()
                with open(part, "ab" if resumed else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        if time.time() - shown > 15:
                            shown = time.time()
                            print(f"  {dest.name}: {have / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
            if total and have < total:
                raise ConnectionError(f"connection closed at {have} of {total} bytes")
            part.replace(dest)
            return dest
        except urllib.error.HTTPError as e:
            if e.code == 416:                       # the .part file does not match the server's file
                part.unlink(missing_ok=True)
            elif e.code in (401, 403, 404):
                raise SystemExit(f"{url} answered {e.code}. Open the link in a browser to check it.")
            error = e
        except OSError as e:
            error = e
        wait = min(60, 5 * attempt)
        print(f"  {dest.name}: {error}. Try {attempt} of {tries}, waiting {wait}s", flush=True)
        time.sleep(wait)
    raise SystemExit(f"Could not download {url}. Run the same command again to continue.")


def get_zip(name):
    dest = config.RAW / name
    if dest.exists() and zipfile.is_zipfile(dest):
        return dest
    print(f"Downloading {name}", flush=True)
    dest.unlink(missing_ok=True)
    fetch(config.ZENODO.format(name=name), dest)
    if not zipfile.is_zipfile(dest):
        dest.unlink()
        raise SystemExit(f"{name} arrived damaged. Run the same command again.")
    return dest


def get_face_model():
    """MediaPipe's face model (3.7 MB). The checksum proves we got the right file."""
    path = config.FACE_MODEL
    if not path.exists():
        print("Downloading the face landmark model", flush=True)
        fetch(config.FACE_MODEL_URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != config.FACE_MODEL_SHA256:
        path.unlink()
        raise SystemExit("The face model file is damaged. Run the same command again.")
    return path


def processed(speaker):
    return (config.PROCESSED / f"s{speaker}_info.json").exists()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=config.PRESETS, default="starter")
    ap.add_argument("--speakers", type=int, nargs="+", help="download these instead of a preset")
    args = ap.parse_args()
    get_face_model()
    get_zip("alignments.zip")
    for s in args.speakers or config.speakers_of(args.preset):
        if s == 21:
            print("Speaker 21 has no video, skipping")
        elif not processed(s):
            get_zip(f"s{s}.zip")
    print("Download finished")
