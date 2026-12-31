"""Trains the small network that turns sounds into new output units (models/sound_units.py).

    python -m training.sound_units clips/ assets/sound_units.npz

clips/ is a folder with videos of people talking. No text is needed: Auto-AVSR itself is the teacher. For each of its
5,049 word pieces the network gets only the sounds of the piece and has to produce weights that react to the lips the
way the piece itself does. Afterwards it can do the same for sounds that are no English word, such as names.
Two networks are trained and their answers averaged. In the published file, one is still the network of version 1.3.

Extra packages: python -m pip install torch onnx cmudict phonemizer-fork espeakng-loader
"""
import argparse
import re
import sys
from pathlib import Path

import cmudict
import espeakng_loader
import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper
from phonemizer.backend import EspeakBackend
from phonemizer.backend.espeak.wrapper import EspeakWrapper
from torch import nn

import config
from models.mouth_extractor import cut_mouths
from models.sound_units import _ID, SIZE, describe
from models.visual_speech_model import AVSR_TOKENS, LipReadingModels
from pipeline.preprocessing import scan_clip
from utils.downloads import path_of


def ctc_layer():
    """The last layer of the network, turned back from 8 bit: (weights, bias)"""
    parts = {i.name: numpy_helper.to_array(i) for i in onnx.load(str(path_of("avsr_encoder"))).graph.initializer
             if i.name in ("onnx::MatMul_3534_Q8", "onnx::MatMul_3534_scales", "ctc_lo.bias")}
    small, scale = parts["onnx::MatMul_3534_Q8"], parts["onnx::MatMul_3534_scales"].reshape(len(AVSR_TOKENS), -1)
    return ((small.astype(np.float32) - 128) * scale[:, :, None]).reshape(len(AVSR_TOKENS), -1), parts["ctc_lo.bias"].astype(np.float32)


# eSpeak writes sounds in IPA. Longest match first
IPA = [x.split("=") for x in """tʃ=CH dʒ=JH eɪ=EY aɪ=AY ɔɪ=OY aʊ=AW oʊ=OW əl=AH_L ɑːɹ=AA_R ɔːɹ=AO_R ɚ=ER ɜː=ER iː=IY uː=UW ɑː=AA ɔː=AO oː=OW i=IY u=UW æ=AE ɛ=EH ɪ=IH
       ʌ=AH ə=AH ɐ=AH ʊ=UH ɑ=AA ɔ=AO ᵻ=IH θ=TH ð=DH ʃ=SH ʒ=ZH ŋ=NG ɹ=R ɾ=T ʔ=T j=Y ɡ=G h=HH b=B d=D f=F k=K l=L m=M n=N p=P s=S t=T v=V w=W z=Z g=G""".split()]
LETTERS = dict(zip("stdynmrlkfpbgvzouhwcj", "S T D IY N M R L K F P B G V Z OW UW HH W K JH".split()))


def from_ipa(text):
    out, i = [], 0
    while i < len(text):
        found = next(((a, b) for a, b in IPA if text.startswith(a, i)), None)
        out += found[1].split("_") if found else []
        i += len(found[0]) if found else 1
    return out


def sounds_of_pieces():
    """{number of a word piece: its sounds}, from the CMU Pronouncing Dictionary, otherwise from eSpeak"""
    words, out, unknown = cmudict.dict(), {}, []
    for number, token in enumerate(AVSR_TOKENS):
        word = token.replace("▁", "").lower()
        if not re.fullmatch("[a-z']+", word) or (len(word) == 1 and token.startswith("▁") and word not in words):
            continue
        if len(word) == 1 and not token.startswith("▁") and word not in "ai":
            out[number] = [LETTERS[word]] if word in LETTERS else []
        elif word in words:
            out[number] = [re.sub(r"\d", "", s) for s in words[word][0]]
        else:
            unknown.append((number, word))
    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    for (number, _), ipa in zip(unknown, EspeakBackend("en-us", with_stress=False).phonemize([w for _, w in unknown])):
        out[number] = from_ipa(ipa.strip())
    return {n: tuple(_ID[s] for s in sounds) for n, sounds in out.items() if sounds}


def look(videos):
    """What the network sees in every picture in which it writes something."""
    models, seen = LipReadingModels("best"), []
    for path in videos:
        try:
            for person in scan_clip(path).people:
                for track in person.tracks:
                    lips, _ = cut_mouths(track.frames, range(min(track.frames), min(max(track.frames) + 1, min(track.frames) + 400)))
                    out = models.look_avsr(lips)
                    seen += [m[0][c[:, 0] < np.log(0.9)] for m, c in zip(out["memory"], out["ctc"])]
        except Exception as e:
            print("skipped", path, e, file=sys.stderr)
    return np.concatenate(seen).astype(np.float32)


def train(seen, steps=2400, hidden=768, seed=0):
    torch.manual_seed(seed)
    weights, bias = ctc_layer()
    pieces = sounds_of_pieces()
    keys = sorted(pieces)
    start = np.array([AVSR_TOKENS[k].startswith("▁") for k in keys])
    x, h = torch.tensor(describe([pieces[k] for k in keys], start)), torch.tensor(seen)
    rows, first = torch.tensor(weights[keys]), torch.tensor(bias[keys])
    written = h @ torch.tensor(weights).T + torch.tensor(bias)
    often = written.softmax(-1).sum(0)
    often[0] = 0
    often = torch.log(0.8 * often[keys] / often.sum() + 0.2 / len(weights))         # frequent pieces win by habit, so this is taken out
    best = written[:, 1:].argmax(1)
    rare = torch.bincount(best, minlength=len(weights)).float()[best] ** -0.5       # pictures with rare pieces are drawn more often
    teacher, spread = h @ rows.T + first, rows.var(0, correction=0).mean()

    body = nn.Sequential(nn.Linear(SIZE, hidden), nn.GELU("tanh"), nn.Dropout(0.3), nn.Linear(hidden, hidden), nn.GELU("tanh"), nn.Dropout(0.3))
    row, begin = nn.Linear(hidden, rows.shape[1]), nn.Linear(hidden, 1)
    row.bias.data = rows.mean(0)
    values = [*body.parameters(), *row.parameters(), *begin.parameters()]
    steady = [v.detach().clone() for v in values]                                   # the average over the last steps is what gets saved
    adam = torch.optim.AdamW(values, 1.5e-3, weight_decay=0.02)
    plan, total = torch.optim.lr_scheduler.OneCycleLR(adam, 1.5e-3, total_steps=steps), 0.0
    for step in range(1, steps + 1):
        part, some = torch.multinomial(rare, 256, replacement=len(h) < 256), torch.randperm(len(keys))[:1600]
        z = body(x[some])
        w = row(z)
        same = F.kl_div((h[part] @ w.T + begin(z)[:, 0] + often[some]).log_softmax(-1), teacher[part][:, some].softmax(-1), reduction="batchmean")
        loss = same + ((w - rows[some]) ** 2).mean() / spread
        adam.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(values, 1.0)
        adam.step()
        plan.step()
        with torch.no_grad():
            keep = min(0.998, step / (step + 9))
            for a, v in zip(steady, values):
                a.mul_(keep).add_(v, alpha=1 - keep)
        total += same.item()
        if step % 200 == 0:
            print(f"step {step} of {steps}: difference to the teacher {total / 200:.3f}", flush=True)
            total = 0.0
    with torch.no_grad():
        for v, a in zip(values, steady):
            v.copy_(a)
    out = {"a": body[0].weight.T, "a0": body[0].bias, "b": body[3].weight.T, "b0": body[3].bias, "row": row.weight.T, "row0": row.bias,
           "start": begin.weight.T, "start0": begin.bias}
    return {k: v.detach().numpy().astype(np.float16) for k, v in out.items()} | {"blank": weights[0], "blank0": bias[0]}


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("clips", type=Path)
    args.add_argument("output", type=Path, nargs="?", default=config.ASSETS / "sound_units.npz")
    args = args.parse_args()
    videos = sorted(p for p in args.clips.rglob("*") if p.suffix.lower().lstrip(".") in [*config.VIDEO_TYPES, "flv"])
    seen = look(videos)
    nets = [train(seen, seed=k) for k in (0, 1)]            # two networks, because they make different mistakes
    np.savez_compressed(args.output, **{k: v if k.startswith("blank") else np.stack([n[k] for n in nets]) for k, v in nets[0].items()})
