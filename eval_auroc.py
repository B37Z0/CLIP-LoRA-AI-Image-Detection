"""
Threshold-agnostic evaluation of the checkpoints.

Recal/accuracy at the default 0.5 threshold isn't indicative of the 
failure modes we care about, so we look at AUROC and AP:
    a) the model can't separate fake from real at all -> AUROC ~ 0.5
    b) the model ranks its fakes above reals, but every score sits below 0.5
       so the recall is low (miscalibrated threshold) -> AUROC high

This script reports AUROC and AP per held-out generator (vs. Real) for every
checkpoint, along with the 0.5-threshold recalls for comparison.

Usage:
    python eval_auroc.py checkpoints_lora/epoch_*.pt
    python eval_auroc.py checkpoints_lora_null_gradprotect/epoch_*.pt
    python eval_auroc.py checkpoints_frozen/epoch_*.pt --no-lora
    python eval_auroc.py checkpoints_lora_nojpeg/epoch_*.pt --jpeg-quality none
    ... add --csv out.csv to save the table.

This script is entirely AI-generated.
"""

import argparse
import csv
import re

import torch
from torch.utils.data import DataLoader

from tinygenimage_dataset import TinyGenImageDataset, CrossGeneratorSplit, build_clip_transform
from model import CLIPLoRADetector


def epoch_of(path):
    m = re.search(r"epoch_(\d+)", path)
    return int(m.group(1)) if m else -1


def auroc(pos, neg):
    """
    P(score_pos > score_neg) with ties counted half (Mann-Whitney U).
    """
    scores = torch.cat([pos, neg])
    ranks = torch.empty_like(scores)
    order = scores.argsort()
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=scores.dtype)
    # average ranks over ties
    uniq, inverse = torch.unique(scores, return_inverse=True)
    sums = torch.zeros(len(uniq), dtype=scores.dtype).index_add_(0, inverse, ranks)
    counts = torch.zeros(len(uniq), dtype=scores.dtype).index_add_(0, inverse, torch.ones_like(ranks))
    ranks = (sums / counts)[inverse]
    n_pos, n_neg = len(pos), len(neg)
    return ((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()


def average_precision(pos, neg):
    """
    AP with fake = positive class.
    """
    scores = torch.cat([pos, neg])
    labels = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))])
    order = scores.argsort(descending=True)
    labels = labels[order]
    tp = labels.cumsum(0)
    precision = tp / torch.arange(1, len(labels) + 1)
    return (precision * labels).sum().item() / len(pos)


@torch.no_grad()
def fake_scores(model, loader, device):
    """
    Returns {source: tensor of P(fake)} over the test set.
    """
    model.eval()
    out = {}
    for pixel_values, _, generators in loader:
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            logits = model(pixel_values.to(device))
        p_fake = logits.float().softmax(dim=1)[:, 1].cpu()  # label 1 = fake
        for p, g in zip(p_fake, generators):
            out.setdefault(g, []).append(p)
    return {g: torch.stack(v) for g, v in out.items()}


def load_checkpoint_into(model, state_dict):
    """
    Tolerate only the grad-protect basis buffers (never used in forward).
    """
    result = model.load_state_dict(state_dict, strict=False)
    bad = [k for k in result.unexpected_keys if not k.startswith("protectbasis_")]
    if result.missing_keys or bad:
        raise RuntimeError(f"checkpoint/model mismatch - missing: {result.missing_keys[:5]}, "
                           f"unexpected: {bad[:5]} (wrong --no-lora?)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--no-lora", action="store_true", help="frozen linear-probe checkpoints")
    parser.add_argument("--jpeg-quality", default=None,
                        help="int, or 'none' for no-JPEG runs (default: from the checkpoint's "
                             "saved config, else 96)")
    parser.add_argument("--rank", type=int, default=None,
                        help="LoRA rank (default: from the checkpoint's saved config, else 8)")
    parser.add_argument("--held-out", nargs="+", default=["Midjourney", "VQDM"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--csv", default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(args.checkpoints, key=epoch_of)

    # Checkpoints from the updated train.py carry their training config; older
    # ones don't, so fall back to the flags / the old defaults (r 8, JPEG q96).
    saved_cfg = torch.load(paths[0], map_location="cpu").get("config", {})
    rank = args.rank if args.rank is not None else saved_cfg.get("lora_r", 8)
    use_lora = (not args.no_lora) and saved_cfg.get("use_lora", True)
    if args.jpeg_quality is not None:
        q = None if args.jpeg_quality.lower() == "none" else int(args.jpeg_quality)
    else:
        q = saved_cfg.get("jpeg_quality", 96)
    print(f"Evaluating with use_lora={use_lora}, r={rank}, jpeg_quality={q}"
          f" (checkpoint config {'found' if saved_cfg else 'absent'}; flags override it)")

    transform = build_clip_transform()
    full_train = TinyGenImageDataset(split="train", transform=transform, jpeg_quality=q)
    full_val = TinyGenImageDataset(split="validation", transform=transform, jpeg_quality=q)
    _, test_set = CrossGeneratorSplit(full_train, full_val, held_out_generators=args.held_out,
                                      split_seed=0).get_splits()
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = CLIPLoRADetector(use_lora=use_lora, r=rank, lora_alpha=rank).to(device)

    rows = []
    for path in paths:
        ckpt = torch.load(path, map_location=device)
        load_checkpoint_into(model, ckpt["model"])
        scores = fake_scores(model, loader, device)
        real = scores["Real"]

        row = {"epoch": epoch_of(path), "real_recall": (real < 0.5).float().mean().item()}
        parts = []
        for g in args.held_out:
            row[f"{g}_recall"] = (scores[g] >= 0.5).float().mean().item()
            row[f"{g}_auroc"] = auroc(scores[g], real)
            row[f"{g}_ap"] = average_precision(scores[g], real)
            parts.append(f"{g} recall {row[f'{g}_recall']:.3f} AUROC {row[f'{g}_auroc']:.3f} "
                         f"AP {row[f'{g}_ap']:.3f}")
        rows.append(row)
        print(f"epoch {row['epoch']}: Real recall {row['real_recall']:.3f} | " + " | ".join(parts))

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {args.csv}")


if __name__ == "__main__":
    main()
