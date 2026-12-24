"""Loads the mouth pictures and splits them into train / seen test / val / unseen test."""
import json
import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import config
from text import encode


def make_splits(preset):
    """Each split is a list of (speaker, row, name, sentence, frames)."""
    p = config.PRESETS[preset]
    splits = {"train": [], "seen_test": [], "val": [], "unseen_test": []}
    for group in ("train", "val", "test"):
        for s in p[group]:
            path = config.PROCESSED / f"s{s}_info.json"
            if not path.exists():
                raise SystemExit(f"Speaker {s} is not ready. Run: python preprocess.py --preset {preset}")
            clips = [(s, i, c["name"], c["text"], c["frames"])
                     for i, c in enumerate(json.loads(path.read_text()))]
            if group == "train":
                keep = min(config.SEEN_TEST_PER_SPEAKER, max(1, len(clips) // 10))
                aside = set(random.Random(s).sample(range(len(clips)), keep))     # same clips every time
                splits["seen_test"] += [c for c in clips if c[1] in aside]
                splits["train"] += [c for c in clips if c[1] not in aside]
            else:
                splits["val" if group == "val" else "unseen_test"] += clips
    return splits


def augment(clip, rng):
    """Small random changes, so the model learns lips and not one person's exact picture."""
    t, h, w = clip.shape
    if rng.random() < 0.5:                                      # mirror left and right
        clip = clip[:, :, ::-1]
    keep = np.repeat(np.arange(t), rng.choice([0, 1, 2], size=t, p=[0.04, 0.92, 0.04]))
    clip = clip[keep]                                           # speak a little faster or slower
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-6, 6), rng.uniform(0.9, 1.12))
    m[:, 2] += rng.uniform(-5, 5), rng.uniform(-3, 3)           # turn, zoom and move the camera
    light = np.clip(np.arange(256) * rng.uniform(0.6, 1.4) + rng.uniform(-20, 20), 0, 255)
    light = light.astype(np.uint8)
    return np.stack([cv2.warpAffine(cv2.LUT(np.ascontiguousarray(f), light), m, (w, h),
                                    borderMode=cv2.BORDER_REPLICATE) for f in clip])


class Clips(Dataset):
    def __init__(self, clips, train=False):
        self.clips, self.train, self.files = clips, train, {}

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        speaker, row, _, sentence, frames = self.clips[i]
        if speaker not in self.files:       # opened from disk only when needed, so RAM stays free
            self.files[speaker] = np.load(config.PROCESSED / f"s{speaker}_frames.npy", mmap_mode="r")
        clip = np.array(self.files[speaker][row, :frames])
        if self.train:
            clip = augment(clip, np.random.default_rng(torch.randint(2**31, (1,)).item()))
        return torch.from_numpy(clip), torch.tensor(encode(sentence))


def collate(batch):
    clips, targets = zip(*batch)
    lengths = torch.tensor([len(c) for c in clips])
    x = torch.zeros(len(clips), 1, int(lengths.max()), *clips[0].shape[1:], dtype=torch.uint8)
    for i, c in enumerate(clips):
        x[i, 0, :len(c)] = c
    y = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True)
    return x, lengths, y, torch.tensor([len(t) for t in targets])


def make_loader(clips, batch, train=False, workers=2):
    return DataLoader(Clips(clips, train), batch, shuffle=train, drop_last=train and len(clips) > batch,
                      collate_fn=collate, num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0)


def pixel_stats(clips, sample=400):
    """Average brightness and spread, measured on training clips only."""
    picked = random.Random(0).sample(clips, min(sample, len(clips)))
    data = Clips(picked)
    pixels = np.concatenate([data[i][0].numpy()[::5].ravel() for i in range(len(picked))])
    return float(pixels.mean()), float(pixels.std())


def normalize(x, stats):
    return (x.float() - stats[0]) / stats[1]
