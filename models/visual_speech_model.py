"""The two pretrained lip-reading networks, run with ONNX Runtime on GPU when there is one, otherwise CPU.

Auto-AVSR    3D convolution + ResNet-18, 12-layer Conformer, CTC layer and 6-layer Transformer decoder
FLARE Large  face and lip streams, large Transformer encoder, Transformer decoder

Both look at pictures only. There is no sound input and no text-generation model anywhere in this file.
"""
import threading

import numpy as np
import onnxruntime as ort

import config
from models.decoder_split import split_decoder
from utils.downloads import path_of
from utils.logging_config import get_logger

log = get_logger("lipread.models")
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


class LipReadingModels:
    """Loads once and is shared by all visitors. ONNX Runtime sessions are safe to use from several threads."""

    def __init__(self, engine="best", on_progress=None):
        self.engine, self.lock = engine, threading.Lock()
        options = ort.SessionOptions()
        options.intra_op_num_threads = config.THREADS
        options.enable_cpu_mem_arena = False        # give memory back after each clip (matters on small servers)
        gpu = "CUDAExecutionProvider"
        wanted = ([gpu] if gpu in ort.get_available_providers() else []) + ["CPUExecutionProvider"]
        files = {key: path_of(key, on_progress) for key in config.ENGINES[engine]["files"]}
        files["avsr_prepare"], files["avsr_step"] = split_decoder()
        del files["avsr_decoder"]
        self.net = {key: ort.InferenceSession(str(path), options, providers=wanted) for key, path in files.items()}
        self.device = "GPU" if "CUDAExecutionProvider" in self.net["avsr_encoder"].get_providers() else "CPU"
        log.info("models ready: %s on %s", ", ".join(config.ENGINES[engine]["models"]), self.device)

    def encode(self, lips, faces, with_flare=True):
        """Look at the clip twice, once as it is and once mirrored, and keep both readings."""
        both = self.engine == "best"
        out = {"avsr": [], "ctc": [], "flare": []}
        for flip in ((False, True) if both else (False,)):
            lip = _mirror(lips) if flip else lips
            memory, ctc = self.net["avsr_encoder"].run(None, {"video": _normalize(lip)})
            kv = self.net["avsr_prepare"].run(None, {"memory": memory.reshape(1, -1, memory.shape[-1])})
            out["avsr"].append({f"kv_{i}": x for i, x in enumerate(kv)})
            out["ctc"].append(ctc.reshape(-1, ctc.shape[-1]).astype(np.float64))
            if both and with_flare:
                face = _mirror(faces) if flip else faces
                enc = self.net["flare_encoder"].run(None, {"face": _normalize(face), "lip": _normalize(lip),
                                                           "face_on": np.ones(1, np.float32)})[0]
                out["flare"].append(enc.reshape(1, -1, enc.shape[-1]))
        return out

    def next_avsr(self, prefixes, memories):
        """Log-probability of every possible next token after each prefix, averaged over both views."""
        return np.mean([self.net["avsr_step"].run(None, {"ys": prefixes, **m})[0] for m in memories], 0).astype(np.float64)

    def next_flare(self, prefixes, memories):
        return np.mean([self.net["flare_decoder"].run(None, {"tokens": prefixes, "enc": m})[0]
                        for m in memories], 0).astype(np.float64)
