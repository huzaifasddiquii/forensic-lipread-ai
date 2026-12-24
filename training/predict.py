"""Read the lips in one video file.

    python predict.py examples/s1_bbaf2n.mpg
"""
import sys
from pathlib import Path

import torch

import config
from dataset import normalize
from model import LipReader
from text import VOCAB, greedy, sentence_from_name


def load_model(path=config.MODELS / "lipreader.pt"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = LipReader(extras=saved["extras"])
    model.load_state_dict(saved["model"])
    return model.eval(), saved


@torch.no_grad()
def read_lips(model, stats, mouths):
    """mouths: (frames, 50, 100). Returns the sentence and [(frame, letter)] showing when it fired."""
    x = normalize(torch.from_numpy(mouths)[None, None], stats)
    logp = model(x)[0]
    best, fired, prev = logp.argmax(-1).tolist(), [], 0
    for t, i in enumerate(best):
        if i != prev and i != 0:
            fired.append((t, VOCAB[i - 1]))
        prev = i
    return greedy(logp), fired


def true_sentence(path):
    """Only for GRID clips, where the file name holds the answer (s1_bbaf2n.mpg)."""
    return sentence_from_name(Path(path).stem.split("_")[-1])


if __name__ == "__main__":
    from mouth import video_to_mouths
    model, saved = load_model()
    for path in sys.argv[1:]:
        text, _ = read_lips(model, saved["stats"], video_to_mouths(path))
        print(f"{path}\n  read: {text}\n  true: {true_sentence(path) or 'unknown'}")
