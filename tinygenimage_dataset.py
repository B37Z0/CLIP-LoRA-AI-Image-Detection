"""
Tiny-GenImage data pipeline.

- Load TheKernel01/Tiny-GenImage from HuggingFace
- Provide cross-generator train/test split -> generalization
  to unseen generators is the project's primary interest

Python 3.15 has a cool lazy import I would've liked to use
instead of the deferred imports but this is fine... 
"""

import io
import random
from typing import Callable, Optional
from PIL import Image
from torch.utils.data import Dataset, Subset

# Tiny-GenImage generator class labels (different from full GenImage)
GENERATOR_NAMES = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]


def jpeg_reencode(image: Image.Image, quality: int) -> Image.Image:
    """
    Round-trip PIL image through JPEG at the specified quality to prevent
    detector from using file format as a shortcut for classification.
    """
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class TinyGenImageDataset(Dataset):
    def __init__(self, split: str = "train", transform: Optional[Callable] = None,
                 jpeg_quality: Optional[int] = 96):
        """
        GenImage's real ImageNet images are JPEG at ~q96 while fakes are lossless
        PNGs, which allows detectors to learn "has JPEG artifacts -> real" 
        (Grommelt et al., 2024) as a shortcut.
        - jpeg_quality=None: do not re-encode images
        - jpeg_quality=<int>: re-encode images as JPEG at the specified quality
        """
        from datasets import load_dataset
        assert split in ("train", "validation")
        self.hf_dataset = load_dataset("TheKernel01/Tiny-GenImage", split=split)
        self.transform = transform
        self.jpeg_quality = jpeg_quality

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        row = self.hf_dataset[idx]
        image = row["image"].convert("RGB") # normalize to 3-channel RGB
        if self.jpeg_quality is not None:
            image = jpeg_reencode(image, self.jpeg_quality)
        label = row["label"]                # 0 = real, 1 = fake
        generator = GENERATOR_NAMES[row["generator"]]
        if self.transform is not None:
            image = self.transform(image)

        # Add generator name for logging per-generator metrics
        return image, label, generator

    def get_generator(self, idx):
        """
        Return generator name for sample idx without decoding image.
        HuggingFace datasets lazily decodes images so skipping the image
        column avoids the JPEG decode cost.
        """
        return GENERATOR_NAMES[self.hf_dataset[idx]["generator"]]

    def get_label(self, idx):
        """
        Return real/fake label similarly to get_generator.
        """
        return self.hf_dataset[idx]["label"]


class PooledDataset(Dataset):
    """
    Pool train and validation splits into one dataset. The original splits are 
    irrelevant for our purposes so we do our own splits.
    """

    def __init__(self, train_dataset: TinyGenImageDataset, val_dataset: TinyGenImageDataset):
        self.parts = (train_dataset, val_dataset)
        self.offset = len(train_dataset)
        # Column access as a shortcut to read generator names in the original order
        self.names = [GENERATOR_NAMES[g] for ds in self.parts for g in ds.hf_dataset["generator"]]

    def __len__(self):
        return len(self.names)

    def _locate(self, idx):
        return (self.parts[0], idx) if idx < self.offset else (self.parts[1], idx - self.offset)

    def __getitem__(self, idx):
        ds, i = self._locate(idx)
        return ds[i]

    def get_generator(self, idx):
        return self.names[idx]


class SubsetWithGenerator(Subset):
    """
    Torch's Subset would drop get_generator so we override it here.
    """

    def get_generator(self, idx):
        return self.dataset.get_generator(self.indices[idx])


class CrossGeneratorSplit:
    """
    Class-balanced cross-generator split.
    - train: All fakes from the non-held-out generators + an equal number of
             reals.
    - test:  All held-out generators' fakes + every remaining real -> 50/50,
             with no image appearing in both train and test.

    Real images are randomly assigned via split_seed (independent of the training
    seed) to ensure fair evaluation across training seeds.

    With held-out {Midjourney, VQDM}:
        train 12,500 fake + 12,500 real; test 5,000 fake + 5,000 real.
    """

    def __init__(self, train_dataset: TinyGenImageDataset, val_dataset: TinyGenImageDataset,
                 held_out_generators: list, split_seed: int = 0):
        self.held_out = set(held_out_generators)
        self.pool = PooledDataset(train_dataset, val_dataset)
        names = self.pool.names

        train_fakes = [i for i, n in enumerate(names) if n != "Real" and n not in self.held_out]
        test_fakes = [i for i, n in enumerate(names) if n in self.held_out]
        reals = [i for i, n in enumerate(names) if n == "Real"]
        assert len(reals) >= len(train_fakes), "not enough real images to balance training"
        random.Random(split_seed).shuffle(reals)
        k = len(train_fakes)

        self.train_indices = sorted(train_fakes + reals[:k])
        self.test_indices = sorted(test_fakes + reals[k:])
        assert not set(self.train_indices) & set(self.test_indices)

    def get_splits(self):
        return (SubsetWithGenerator(self.pool, self.train_indices),
                SubsetWithGenerator(self.pool, self.test_indices))

    def counts(self):
        """
        Per-generator counts for (train, test).
        """
        def tally(indices):
            c = {}
            for i in indices:
                c[self.pool.names[i]] = c.get(self.pool.names[i], 0) + 1
            return c
        return tally(self.train_indices), tally(self.test_indices)


def build_clip_transform(model_id: str = "openai/clip-vit-large-patch14"):
    """
    Build a transform that preprocesses PIL images exactly as CLIP expects.
    """
    from transformers import CLIPImageProcessor
    processor = CLIPImageProcessor.from_pretrained(model_id)

    def transform(image: Image.Image):
        # processor() returns a BatchFeature dict; pixel_values is the key
        # and contains processed image tensors. [0] unwraps the added batch
        # dimension so the DataLoader can rebatch.
        return processor(images=image, return_tensors="pt")["pixel_values"][0]

    return transform


if __name__ == "__main__":
    transform = build_clip_transform()
    train_ds = TinyGenImageDataset(split="train", transform=transform)
    val_ds = TinyGenImageDataset(split="validation", transform=transform)
    print(f"Train-split samples: {len(train_ds)} | Validation-split samples: {len(val_ds)}")
    print("-" * 70)

    held_out = ["Midjourney", "VQDM"]
    splitter = CrossGeneratorSplit(train_ds, val_ds, held_out)
    train_set, test_set = splitter.get_splits()
    train_counts, test_counts = splitter.counts()
    print(f"train: {len(train_set)} | test: {len(test_set)}")
    print(f"train per-generator: {train_counts}")
    print(f"test per-generator:  {test_counts}")

    assert not set(held_out) & set(train_counts), "held-out generators leaked into train"
    assert "Real" in test_counts and all(g in test_counts for g in held_out)
    for name, c in (("train", train_counts), ("test", test_counts)):
        real = c.get("Real", 0)
        print(f"{name}: {real} real / {sum(c.values()) - real} fake")
    print("-" * 70)

    image, label, gen = train_set[0]
    print(f"Sample tensor {tuple(image.shape)}, label {label}, generator {gen}")
    print("Split verified: no overlap, held-out generators only in test.")


"""
Train-split samples: 28000 | Validation-split samples: 7000
----------------------------------------------------------------------
train: 25000 | test: 10000
train per-generator: {'Real': 12500, 'ADM': 2500, 'BigGAN': 2500, 'GLIDE': 2500, 'SD15': 2500, 'Wukong': 2500}
test per-generator:  {'Real': 5000, 'Midjourney': 2500, 'VQDM': 2500}
train: 12500 real / 12500 fake
test: 5000 real / 5000 fake
----------------------------------------------------------------------
Sample tensor (3, 224, 224), label 0, generator Real
Split verified: no overlap, held-out generators only in test.
"""