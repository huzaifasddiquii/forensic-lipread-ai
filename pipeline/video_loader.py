"""Makes the working copies. The original upload is only ever read, never changed."""
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

import config


def working_size(width, height, side=None):
    """Even numbers, longest side at most MAX_SIDE."""
    k = min(1.0, (side or config.MAX_SIDE) / max(width, height))
    return max(2, int(round(width * k / 2)) * 2), max(2, int(round(height * k / 2)) * 2)


def open_video(path):
    return cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, config.VIDEO_THREADS])


def displayed_size(path):
    """Width and height after the phone's rotation flag has been applied."""
    cap = open_video(path)
    ok, frame = cap.read()
    cap.release()
    return (frame.shape[1], frame.shape[0]) if ok else (0, 0)


def _ffmpeg(path):
    return [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-nostdin", "-loglevel", "error", "-threads", str(config.VIDEO_THREADS),
            "-i", str(path)]


def _skip_options(path):
    """Phones often film 60 pictures per second and only 25 are used. When every second one can be left out without
    decoding it, a 4K video is ready in half the time. Tried on the first second, because not every video allows it."""
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not 49 <= fps <= 240:
        return []
    skip, cmd = ["-skip_frame", "noref"], _ffmpeg(path)
    cmd[cmd.index("-i"):cmd.index("-i")] = skip
    cmd += ["-t", "1", "-an", "-sn", "-fps_mode", "passthrough", "-vf", "scale=32:-2", "-f", "framecrc", "-"]
    lines = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=120).stdout.splitlines()
    unit = next((l.split(":")[1] for l in lines if l.startswith("#tb")), "1/1000").split("/")
    times = [int(l.split(",")[2]) * int(unit[0]) / int(unit[1]) for l in lines if l and l[0] != "#"]
    even = len(times) >= config.FPS and max(np.diff(times)) < 1.1 / config.FPS
    return skip if even else []


def _preview_options():
    return ["-c:v", "libx264", "-threads", str(config.VIDEO_THREADS), "-preset", "veryfast", "-crf", "26", "-g", "25",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", "-sn"]


def _preview_size(height):
    return f"scale=-2:'min({height},trunc(ih/2)*2)'"


TURNS = {0: "", 90: "transpose=1,", 180: "hflip,vflip,", 270: "transpose=2,"}      # degrees clockwise


def samples(path, count=6):
    """A few whole pictures from the beginning, for quick checks. Only key frames are decoded, so it is fast in 4K too."""
    w, h = displayed_size(path)
    cmd = _ffmpeg(path)
    cmd[cmd.index("-i"):cmd.index("-i")] = ["-skip_frame", "nokey"]
    cmd += ["-an", "-sn", "-fps_mode", "passthrough", "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    data = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120).stdout
    size = w * h * 3
    return [np.frombuffer(data, np.uint8, size, i * size).reshape(h, w, 3) for i in range(len(data) // size)] if size else []


def frames(path, preview=None, height=480, turn=0, side=None):
    """Yields (index, picture) at exactly 25 pictures per second, so index / 25 is the time in seconds.

    Pictures go straight from ffmpeg to Python, so nothing is compressed a second time. '-an' drops the
    sound: no later step can use it, even by accident.
    With 'preview', a small silent copy for the browser is written in the same go, so a big video is decoded only once.
    turn: degrees clockwise that bring the picture upright. side: longest side of the pictures, if not the usual one.
    """
    w, h = displayed_size(path)
    w, h = working_size(*((h, w) if turn in (90, 270) else (w, h)), side)
    upright = TURNS[turn]
    raw = ["-an", "-sn", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    source = _ffmpeg(path)
    source[source.index("-i"):source.index("-i")] = _skip_options(path)
    if preview:
        cmd = source + ["-filter_complex", f"[0:v:0]fps={config.FPS},{upright}split[a][b];[a]scale={w}:{h}[big];[b]{_preview_size(height)}[small]",
                               "-map", "[big]"] + raw + ["-map", "[small]"] + _preview_options() + [str(preview)]
    else:
        cmd = source + ["-vf", f"fps={config.FPS},{upright}scale={w}:{h}"] + raw
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=w * h * 3)
    try:
        i = 0
        while len(data := proc.stdout.read(w * h * 3)) == w * h * 3:
            yield i, np.frombuffer(data, np.uint8).reshape(h, w, 3)
            i += 1
        proc.wait(60)                       # let it finish writing the preview
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def preview_mp4(path, out, height=480, turn=0):
    """A small silent copy that every browser can play."""
    subprocess.run(_ffmpeg(path) + ["-vf", f"fps={config.FPS},{TURNS[turn]}{_preview_size(height)}"] + _preview_options() + [str(out)], check=True)
    return out
