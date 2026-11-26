"""
Audit Tiny-GenImage for file-format shortcuts: per generator, the stored
encoding (JPEG/PNG/...), image size, and estimated JPEG quality.

If reals and fakes differ systematically on any of these, a detector can
separate them without learning anything about generation (Grommelt et al.,
2024: GenImage reals are ImageNet JPEGs at ~q96, fakes are PNGs, and each
generator has a fixed output size).

Reads only file headers (decode=False + lazy PIL open), so it's fast.
Usage: python audit_formats.py

This script is entirely AI-generated.
"""

import io
from collections import Counter, defaultdict

from PIL import Image

from tinygenimage_dataset import GENERATOR_NAMES

# IJG standard luminance quantization table (Annex K), for quality estimation.
STD_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
            14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
            18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
            49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]


def ijg_table(q):
    scale = 5000 / q if q < 50 else 200 - 2 * q
    return [min(max((v * scale + 50) // 100, 1), 255) for v in STD_LUMA]


IJG = {q: ijg_table(q) for q in range(1, 101)}


def estimate_quality(img):
    """Nearest IJG quality to the image's luminance table (None if not JPEG).
    Exact for libjpeg/PIL-encoded files; approximate for custom tables."""
    tables = getattr(img, "quantization", None)
    if not tables or 0 not in tables:
        return None
    luma = sorted(tables[0])  # order-independent comparison (zigzag vs natural)
    return min(IJG, key=lambda q: sum(abs(a - b) for a, b in zip(luma, sorted(IJG[q]))))


def main():
    from datasets import Image as HFImage, load_dataset

    fmt = defaultdict(Counter)
    size = defaultdict(Counter)
    quality = defaultdict(Counter)
    mode = defaultdict(Counter)

    for split in ("train", "validation"):
        ds = load_dataset("TheKernel01/Tiny-GenImage", split=split)
        ds = ds.cast_column("image", HFImage(decode=False))  # raw bytes, no pixel decode
        for row in ds:
            g = GENERATOR_NAMES[row["generator"]]
            img = Image.open(io.BytesIO(row["image"]["bytes"]))  # header only
            fmt[g][img.format] += 1
            mode[g][img.mode] += 1
            w, h = img.size
            size[g]["x".join(map(str, img.size)) if w == h else f"{w}x{h}"] += 1
            q = estimate_quality(img)
            if q is not None:
                quality[g][q] += 1

    for g in sorted(fmt, key=lambda n: (n != "Real", n)):
        n = sum(fmt[g].values())
        print(f"\n== {g} ({n} images)")
        print(f"  format:  {dict(fmt[g])}")
        print(f"  mode:    {dict(mode[g])}")
        print(f"  sizes:   {len(size[g])} distinct; top {size[g].most_common(5)}")
        if quality[g]:
            print(f"  JPEG q:  top {quality[g].most_common(5)}")


if __name__ == "__main__":
    main()


"""
== Real (17500 images)
  format:  {'JPEG': 17500}
  mode:    {'RGB': 17220, 'L': 280}
  sizes:   3703 distinct; top [('500x375', 4360), ('500x333', 1502), ('375x500', 1347), ('333x500', 520), ('500x334', 415)]
  JPEG q:  top [(96, 12298), (75, 782), (80, 707), (90, 436), (92, 394)]

== ADM (2500 images)
  format:  {'PNG': 2500}
  mode:    {'RGBA': 2500}
  sizes:   1 distinct; top [('256x256', 2500)]

== BigGAN (2500 images)
  format:  {'PNG': 2500}
  mode:    {'RGB': 2500}
  sizes:   1 distinct; top [('128x128', 2500)]

== GLIDE (2500 images)
  format:  {'PNG': 2500}
  mode:    {'RGB': 2500}
  sizes:   1 distinct; top [('256x256', 2500)]

== Midjourney (2500 images)
  format:  {'PNG': 2500}
  mode:    {'RGB': 2500}
  sizes:   2 distinct; top [('1024x1024', 2499), ('512x512', 1)]

== SD15 (2500 images)
  format:  {'PNG': 2500}
  mode:    {'RGB': 2500}
  sizes:   1 distinct; top [('512x512', 2500)]

== VQDM (2500 images)
  format:  {'PNG': 2500}
  mode:    {'RGB': 2500}
  sizes:   1 distinct; top [('256x256', 2500)]

== Wukong (2500 images)
  format:  {'PNG': 2500}
  mode:    {'RGB': 2500}
  sizes:   1 distinct; top [('512x512', 2500)]
"""
