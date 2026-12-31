"""Every setting of the app. Anything marked env can be changed without touching the code."""
import os
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "Forensic LipRead AI"
VERSION = "1.4.0"
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
WEIGHTS = Path(os.environ.get("LIPREAD_WEIGHTS", ROOT / "weights"))         # env: where models are stored
OUTPUTS = ROOT / "outputs"

# ---- video limits -------------------------------------------------------------------------------
VIDEO_TYPES = ["mp4", "avi", "mov", "mpg", "mpeg", "webm", "mkv"]
MAX_UPLOAD_MB = int(os.environ.get("LIPREAD_MAX_UPLOAD_MB", 200))           # env (also .streamlit/config.toml)
MAX_SECONDS = int(os.environ.get("LIPREAD_MAX_SECONDS", 180))               # env: longest clip
MAX_CLIPS = 4
MIN_SECONDS = 0.4
FPS = 25                    # both lip-reading models were trained on 25 frames per second
MAX_SIDE = 1920             # bigger frames are scaled down in the working copy
ZOOM_SIDE = 3840            # with a small face, up to this many pixels of the original are used
VIDEO_THREADS = 2           # every extra thread holds several whole pictures. 16 threads on a 4K video take about 1 GB

# ---- faces --------------------------------------------------------------------------------------
DETECT_EVERY = 3            # look for new faces every 3rd frame, follow known faces in between
MAX_PEOPLE = 4
MIN_TRACK_SECONDS = 0.5
PATCH = 320                 # each face is kept as a small picture of this size
GOOD_MOUTH_PX = 30          # below this the mouth has too few pixels to read well
POOR_MOUTH_PX = 16
MAX_TURN_ANGLE = 45         # degrees the head may turn sideways before the lips are half hidden

# ---- reading ------------------------------------------------------------------------------------
MAX_CHUNK_SECONDS = 9.0     # long speech is cut at pauses into pieces of at most this length
THREADS = int(os.environ.get("LIPREAD_THREADS", 0)) or min(4, os.cpu_count() or 1)      # env
FLARE_WEIGHT = 0.3          # share of FLARE in the combined score, chosen by leave-one-clip-out (evaluation/)
CTC_WEIGHT = 0.1            # value published with Auto-AVSR

# ---- saving -------------------------------------------------------------------------------------
# On a public website every visitor shares the same disk, so sessions are written to disk only when
# the owner turns this on for a private installation.
SAVE_TO_DISK = os.environ.get("LIPREAD_SAVE_TO_DISK", "0") == "1"           # env

DISCLAIMER = ("AI-generated visual speech predictions are probabilistic and may be inaccurate. They are "
              "investigative leads, not verified statements or standalone forensic evidence. Independent "
              "expert review and corroboration are required.")


@dataclass(frozen=True)
class ModelFile:
    key: str
    filename: str
    url: str
    sha256: str
    megabytes: int


_AVSR = "https://github.com/msanvido/lipreader/releases/download/v0.2.0-models/"
_FLARE = "https://github.com/sloemo01/thin-stt/releases/download/lips-models-v1/"
_YUNET = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/"
_MEDIAPIPE = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"

# To host the files yourself, set LIPREAD_MODEL_MIRROR to a folder URL that holds all the files.
_MIRROR = os.environ.get("LIPREAD_MODEL_MIRROR", "").rstrip("/")            # env


def _file(key, filename, base, sha256, megabytes):
    return ModelFile(key, filename, f"{_MIRROR}/{filename}" if _MIRROR else base + filename, sha256, megabytes)


FILES = {f.key: f for f in (
    _file("detector", "face_detection_yunet_2023mar.onnx", _YUNET,
          "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", 1),
    _file("landmarks", "face_landmarker.task", _MEDIAPIPE,
          "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff", 4),
    _file("avsr_encoder", "lrs3_vsr_ctc_q8.onnx", _AVSR,
          "caf7f6e9abb00433bfce08a10717c6c4ec4634311599c3b1494a00a0d53d69ce", 308),
    _file("avsr_decoder", "lrs3_vsr_decoder_q4.onnx", _AVSR,
          "e4fdd420b44e8d1669cb024c755e3dd9c2d80f320bf05688cab1ac417803b928", 54),
    _file("flare_encoder", "flare_enc.int8.onnx", _FLARE,
          "83178972c080d1729559adb74a01a8fa971581f84c1c59af4035cdbf31009f80", 387),
    _file("flare_decoder", "flare_dec.int8.onnx", _FLARE,
          "81228bf3df98f865142abf62e34f69f1a38d09485135ae72b349ad48532bba78", 61),
)}

ENGINES = {
    "best": {"label": "Best accuracy", "models": ["Auto-AVSR", "FLARE Large"],
             "files": ["avsr_encoder", "avsr_decoder", "flare_encoder", "flare_decoder"]},
    "fast": {"label": "Faster", "models": ["Auto-AVSR"], "files": ["avsr_encoder", "avsr_decoder"]},
}

MODEL_CARDS = {
    "Auto-AVSR": {"version": "LRS3_V_WER19.1, 8-bit ONNX", "source": "https://github.com/mpc001/auto_avsr",
                  "published": "19.1% word error rate on LRS3 (full-size model)",
                  "licence": "Code Apache 2.0. Weights: research and non-commercial use"},
    "FLARE Large": {"version": "exp_22_2_large finetuned, 8-bit ONNX", "source": "https://github.com/jxzhanggg/FLARE",
                    "published": "15.9% word error rate on LRS3 (reported by the ONNX export)",
                    "licence": "Code MIT. Weights CC BY-NC 4.0: non-commercial use"},
    "YuNet": {"version": "2023mar", "source": "https://github.com/opencv/opencv_zoo", "licence": "MIT",
              "published": "Finds faces"},
    "MediaPipe Face Landmarker": {"version": "float16/1", "source": "https://ai.google.dev/edge/mediapipe",
                                  "licence": "Apache 2.0", "published": "Finds 478 points on each face"},
}
