"""All the settings in one place: image size, folders and which speakers go where."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"                  # downloaded zip files
PROCESSED = DATA / "processed"      # mouth crops, ready for training
EXAMPLES = ROOT / "examples"        # a few full clips of unseen speakers, for the demo app
MODELS = ROOT / "models"
RUNS = ROOT / "runs"

FPS = 25                            # GRID videos are 25 frames per second, 3 seconds long
MOUTH_W, MOUTH_H = 100, 50          # size of one mouth picture

FACE_MODEL = MODELS / "face_landmarker.task"
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
FACE_MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
ZENODO = "https://zenodo.org/records/3625687/files/{name}?download=1"

ALL_SPEAKERS = [s for s in range(1, 35) if s != 21]     # there is no video for speaker 21

# train : the model learns from these people. 100 of their sentences are kept aside,
#         and those give the "seen speakers" score.
# val   : new people, used only to pick the best epoch.
# test  : new people, used once at the end. These give the "unseen speakers" score.
PRESETS = {
    "mini":    {"train": [3, 4], "val": [5], "test": [1]},
    "starter": {"train": [3, 4, 5, 6, 7, 8, 11, 15], "val": [10], "test": [1, 22]},
    # s1, s2, s20 and s22 are the four test speakers used in the LipNet paper
    "full":    {"train": [s for s in ALL_SPEAKERS if s not in (1, 2, 20, 22, 10, 16)],
                "val": [10, 16], "test": [1, 2, 20, 22]},
}
SEEN_TEST_PER_SPEAKER = 100


def speakers_of(preset):
    p = PRESETS[preset]
    return p["train"] + p["val"] + p["test"]
