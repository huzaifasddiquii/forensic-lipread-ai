"""The two pretrained lip-reading networks, run with ONNX Runtime on GPU when there is one, otherwise CPU.

Auto-AVSR    3D convolution + ResNet-18, 12-layer Conformer, CTC layer and 6-layer Transformer decoder
FLARE Large  face and lip streams, large Transformer encoder, Transformer decoder

Both look at pictures only. There is no sound input and no text-generation model anywhere in this file.
"""
import numpy as np
import onnxruntime as ort

import config
from models.decoder_split import split_decoder
from utils.downloads import path_of

MEAN, STD = 0.421, 0.165        # brightness values both models were trained with

AVSR_TOKENS = (["<blank>"] + [line.split()[0] for line in
                              (config.ASSETS / "autoavsr_units.txt").read_text(encoding="utf-8").splitlines()] + ["<eos>"])
FLARE_TOKENS = (["<s>", "<pad>", "</s>", "<unk>"] + [line.split()[0] for line in
                (config.ASSETS / "flare_dict.txt").read_text(encoding="utf-8").splitlines()])
AVSR_EOS, FLARE_EOS = len(AVSR_TOKENS) - 1, 2


def _normalize(pictures):
    return ((pictures.astype(np.float32) / 255 - MEAN) / STD)[None, None]


def _mirror(pictures):
    return pictures[:, :, ::-1]


class _Networks(dict):
    """Loads a network the moment somebody asks for it."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def __missing__(self, name):
        self[name] = self.owner.load(name)
        return self[name]


class LipReadingModels:
    """Loads each network when it is needed for the first time.

    keep=False: a network is thrown out as soon as its part is done, so only one big one is in memory at any time.
    That costs a second or two per reading and saves about half of the memory.
    """

    def __init__(self, engine="best", keep=True):
        self.engine, self.keep, self.device, self.net = engine, keep, "CPU", _Networks(self)

    def done_with(self, *names):
        for name in names:
            if not self.keep:
                self.net.pop(name, None)

    def load(self, name):
        options = ort.SessionOptions()
        options.intra_op_num_threads = config.THREADS
        # The two big encoders give their memory back after every run. The small ones run hundreds of times and reuse it.
        options.enable_cpu_mem_arena = not name.endswith("encoder")
        gpu = "CUDAExecutionProvider"
        wanted = ([gpu] if gpu in ort.get_available_providers() else []) + ["CPUExecutionProvider"]
        parts = ("avsr_prepare", "avsr_step")
        path = split_decoder()[parts.index(name)] if name in parts else path_of(name)
        session = ort.InferenceSession(str(path), options, providers=wanted)
        self.device = "GPU" if gpu in session.get_providers() else "CPU"
        return session

    # Every clip is looked at twice, once as it is and once mirrored, and both readings are kept.
    @property
    def views(self):
        return (False, True) if self.engine == "best" else (False,)

    def look_avsr(self, lips):
        out = {"memory": [], "ctc": [], "flare": []}
        for flip in self.views:
            memory, ctc = self.net["avsr_encoder"].run(None, {"video": _normalize(_mirror(lips) if flip else lips)})
            out["memory"].append(memory.reshape(1, -1, memory.shape[-1]))
            out["ctc"].append(ctc.reshape(-1, ctc.shape[-1]).astype(np.float64))
        return out

    def look_flare(self, lips, faces):
        out = []
        for flip in self.views:
            lip, face = (_mirror(lips), _mirror(faces)) if flip else (lips, faces)
            enc = self.net["flare_encoder"].run(None, {"face": _normalize(face), "lip": _normalize(lip), "face_on": np.ones(1, np.float32)})[0]
            out.append(enc.reshape(1, -1, enc.shape[-1]))
        return out

    def prepare_decoder(self, seen):
        """Adds what the Auto-AVSR decoder needs at every step. It is big, so it is made right before decoding."""
        kv = [self.net["avsr_prepare"].run(None, {"memory": m}) for m in seen["memory"]]
        return {**seen, "avsr": [{f"kv_{i}": x for i, x in enumerate(one)} for one in kv]}

    def next_avsr(self, prefixes, memories):
        """Log-probability of every possible next token after each prefix, averaged over both views."""
        return np.mean([self.net["avsr_step"].run(None, {"ys": prefixes, **m})[0] for m in memories], 0).astype(np.float64)

    def next_flare(self, prefixes, memories):
        return np.mean([self.net["flare_decoder"].run(None, {"tokens": prefixes, "enc": m})[0]
                        for m in memories], 0).astype(np.float64)
