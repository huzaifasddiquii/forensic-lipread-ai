"""Makes the working copies. The original upload is only ever read, never changed."""
import subprocess

import imageio_ffmpeg
import numpy as np

import config


def working_size(width, height):
    """Even numbers, longest side at most MAX_SIDE."""
    k = min(1.0, config.MAX_SIDE / max(width, height))
    return max(2, int(round(width * k / 2)) * 2), max(2, int(round(height * k / 2)) * 2)


def displayed_size(path):
    """Width and height after the phone's rotation flag has been applied."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    return (frame.shape[1], frame.shape[0]) if ok else (0, 0)


def frames(path):
    """Yields (index, picture) at exactly 25 pictures per second, so index / 25 is the time in seconds.

    Pictures go straight from ffmpeg to Python, so nothing is compressed a second time. '-an' drops the
    sound: no later step can use it, even by accident.
    """
    w, h = working_size(*displayed_size(path))
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-i", str(path), "-an", "-sn",
           "-vf", f"fps={config.FPS},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=w * h * 3)
    try:
        i = 0
        while len(data := proc.stdout.read(w * h * 3)) == w * h * 3:
            yield i, np.frombuffer(data, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def preview_mp4(path, out, height=480):
    """A small silent copy that every browser can play."""
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-nostdin", "-loglevel", "error", "-i", str(path), "-an",
                    "-vf", f"fps={config.FPS},scale=-2:'min({height},ih)'", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "26", "-g", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
    return out
