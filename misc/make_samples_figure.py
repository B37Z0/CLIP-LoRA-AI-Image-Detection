"""
Build samples.png: one cleaned 224x224 model input per
source (Real + 7 generators), using the same pipeline as training
(RGB -> JPEG q96 re-encode -> CLIP shortest-side resize 224 + center crop).

CPU only; reads Tiny-GenImage from the local Hugging Face cache.
Run from the repo root:  python make_samples_figure.py

This script is entirely AI-generated.
"""

import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torchvision.transforms as T

from tinygenimage_dataset import TinyGenImageDataset, jpeg_reencode

ORDER = ["Real", "ADM", "BigGAN", "GLIDE", "SD15", "Wukong", "Midjourney", "VQDM"]
LABELS = {"SD15": "SD v1.5", "Midjourney": "Midjourney*", "VQDM": "VQDM*"}

# Same geometry as CLIPImageProcessor (bicubic shortest-side resize + center crop),
# kept un-normalized so the image is viewable.
clip_geom = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
                       T.CenterCrop(224)])

ds = TinyGenImageDataset(split="train", transform=None, jpeg_quality=None)
gens = ds.hf_dataset["generator"]
from tinygenimage_dataset import GENERATOR_NAMES
by_source = {}
for i, g in enumerate(gens):
    by_source.setdefault(GENERATOR_NAMES[g], []).append(i)

rng = random.Random(1)
fig, axes = plt.subplots(1, len(ORDER), figsize=(5.5, 0.95))
for ax, src in zip(axes, ORDER):
    idx = rng.choice(by_source[src])
    raw = ds.hf_dataset[idx]["image"]
    w, h = raw.size
    img = clip_geom(jpeg_reencode(raw.convert("RGB"), 96))
    ax.imshow(img)
    ax.set_axis_off()
    ax.set_title(f"{LABELS.get(src, src)}\n{raw.format or ''} {w}x{h}", fontsize=6, family="serif", pad=2)

fig.subplots_adjust(left=0, right=1, top=0.78, bottom=0, wspace=0.05)
fig.savefig("samples.png", dpi=200, bbox_inches="tight")
print("wrote samples.png  (* = held-out generator)")
