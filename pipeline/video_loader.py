"""Makes the working copies. The original upload is only ever read, never changed."""
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

import config


def working_size(width, height):
    """Even numbers, longest side at most MAX_SIDE."""
    k = min(1.0, config.MAX_SIDE / max(width, height))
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


def _preview_options():
    return ["-c:v", "libx264", "-threads", str(config.VIDEO_THREADS), "-preset", "veryfast", "-crf", "26", "-g", "25",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", "-sn"]


def _preview_size(height):
    return f"scale=-2:'min({height},trunc(ih/2)*2)'"


def frames(path, preview=None, height=480):
    """Yields (index, picture) at exactly 25 pictures per second, so index / 25 is the time in seconds.

    Pictures go straight from ffmpeg to Python, so nothing is compressed a second time. '-an' drops the
    sound: no later step can use it, even by accident.
    With 'preview', a small silent copy for the browser is written in the same go, so a big video is decoded only once.
    """
    w, h = working_size(*displayed_size(path))
    raw = ["-an", "-sn", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    if preview:
        cmd = _ffmpeg(path) + ["-filter_complex", f"[0:v:0]fps={config.FPS},split[a][b];[a]scale={w}:{h}[big];[b]{_preview_size(height)}[small]",
                               "-map", "[big]"] + raw + ["-map", "[small]"] + _preview_options() + [str(preview)]
    else:
        cmd = _ffmpeg(path) + ["-vf", f"fps={config.FPS},scale={w}:{h}"] + raw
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


def preview_mp4(path, out, height=480):
    """A small silent copy that every browser can play."""
    subprocess.run(_ffmpeg(path) + ["-vf", f"fps={config.FPS},{_preview_size(height)}"] + _preview_options() + [str(out)], check=True)
    return out
