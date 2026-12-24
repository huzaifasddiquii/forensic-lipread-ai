"""Measure the trained model on seen and unseen speakers and write the results into the README.

    python evaluate.py --name starter
"""
import argparse
import difflib
import json
import os
import re
from collections import Counter

import torch

import config
from dataset import make_loader, make_splits, normalize
from model import LipReader
from text import SLOTS, cer, greedy, wer


@torch.no_grad()
def read_all(model, loader, stats, device):
    model.eval()
    truths, preds = [], []
    for x, x_len, _, _ in loader:
        with torch.autocast(device, enabled=device == "cuda"):
            logp = model(normalize(x.to(device), stats), x_len)
        preds += [greedy(p[:n]) for p, n in zip(logp.float().cpu(), x_len)]
    truths = [c[3] for c in loader.dataset.clips]
    return truths, preds


def slot_accuracy(truths, preds):
    """How often each of the six words is right."""
    right = [0] * len(SLOTS)
    for t, p in zip(truths, preds):
        for block in difflib.SequenceMatcher(None, t.split(), p.split(), autojunk=False).get_matching_blocks():
            for i in range(block.a, block.a + block.size):
                right[i] += 1
    return {name: r / len(truths) for name, r in zip(SLOTS, right)}


def score(truths, preds):
    return {"clips": len(truths), "cer": cer(truths, preds), "wer": wer(truths, preds),
            "sentences_right": sum(t == p for t, p in zip(truths, preds)) / len(truths),
            "words": slot_accuracy(truths, preds)}


def draw_curve(log, path):
    """Word error rate per epoch: seen speakers against the new val speakers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft = "#191919", "#666666"
    fig, ax = plt.subplots(figsize=(7.5, 4), dpi=150, facecolor="white")
    ax.set_facecolor("white")
    x = [r["epoch"] for r in log]
    for key, label, color in (("val_wer", "New speakers (val)", "#f47230"),
                              ("seen_test_wer", "Speakers seen in training", "#257de0")):
        ax.plot(x, [100 * r[key] for r in log], color=color, lw=2, label=label)
    ax.set_title("Word error rate after each epoch", loc="left", color=ink, fontsize=12)
    ax.set_xlabel("Epoch", color=soft)
    ax.set_ylabel("Wrong words (%)", color=soft)
    ax.set_ylim(0, max(100, 100 * max(r["val_wer"] for r in log)))
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax.tick_params(colors=soft, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.legend(frameon=False, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="starter", help="folder name inside runs/")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()

    run = config.RUNS / args.name
    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(run / "best.pt", map_location=device, weights_only=True)
    model = LipReader(extras=saved["extras"]).to(device)
    model.load_state_dict(saved["model"])
    splits = make_splits(saved["preset"])
    speakers = config.PRESETS[saved["preset"]]

    def names(group):
        return ", ".join(f"s{s}" for s in speakers[group])

    results, samples = {}, []
    for split, label in (("seen_test", f"Seen in training ({names('train')}), new sentences"),
                         ("unseen_test", f"Never seen ({names('test')})")):
        loader = make_loader(splits[split], args.batch, workers=args.workers)
        truths, preds = read_all(model, loader, saved["stats"], device)
        results[label] = score(truths, preds)
        if split == "unseen_test":
            for s in speakers["test"] if len(speakers["test"]) > 1 else []:
                rows = [i for i, c in enumerate(splits[split]) if c[0] == s]
                results[f"only s{s}"] = score([truths[i] for i in rows], [preds[i] for i in rows])
            samples = [(truths[i], preds[i]) for i in range(0, len(truths), max(1, len(truths) // 6))][:6]
            # what you get with no lip reading at all: the same most common words every time
            common = [Counter(c[3].split()[i] for c in splits["train"]).most_common(1)[0][0] for i in range(6)]
            guess = [" ".join(common)] * len(truths)
            results["No model, same guess every time"] = score(truths, guess)

    lines = [f"Preset `{saved['preset']}`, best epoch {saved['epoch']}, greedy decoding.", "",
             "| Speakers | Clips | CER | WER | Whole sentence right |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {r['clips']} | {r['cer']:.1%} | {r['wer']:.1%} | {r['sentences_right']:.1%} |"
              for k, r in results.items()]
    seen, unseen = list(results.values())[:2]
    lines += ["", "How often each word is right:", "", "| Word | Seen speakers | Unseen speakers |", "|---|---|---|"]
    lines += [f"| {w} | {seen['words'][w]:.1%} | {unseen['words'][w]:.1%} |" for w in SLOTS]
    lines += ["", "Some unseen-speaker clips:", "", "| True sentence | Model read |", "|---|---|"]
    lines += [f"| {t} | {p or '(nothing)'} |" for t, p in samples]
    report = "\n".join(lines)
    print(report)

    (run / "results.json").write_text(json.dumps(results, indent=1))
    (run / "results.md").write_text(report + "\n")
    log = json.loads((run / "log.json").read_text())
    draw_curve(log, run / "curve.png")
    readme = config.ROOT / "README.md"
    if readme.exists():
        block = f"<!-- results -->\n{report}\n\n![Word error rate per epoch](runs/{args.name}/curve.png)\n<!-- /results -->"
        text = re.sub(r"<!-- results -->.*?<!-- /results -->", lambda _: block, readme.read_text(), flags=re.S)
        readme.write_text(text)
    # a copy that also carries its test results
    config.MODELS.mkdir(exist_ok=True)
    torch.save({**saved, "seen_wer": seen["wer"], "unseen_wer": unseen["wer"]}, config.MODELS / "lipreader.pt")
    print(f"\nSaved to {run} and README.md")


if __name__ == "__main__":
    main()
