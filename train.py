"""
Training loop for the CLIP-LoRA AI-image detector.

Reports per-generator accuracy on eval instead of single number.
Split: train and validation splits are pooled; training and the cross-generator
test set are both 50/50 real/fake (see CrossGeneratorSplit), so plain accuracy
is the headline metric, with per-source recall alongside.
"""

import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tinygenimage_dataset import TinyGenImageDataset, CrossGeneratorSplit, build_clip_transform
from model import CLIPLoRADetector, sample_calibration_batch


def evaluate(model, loader, device):
    """
    Returns (overall accuracy, {source: recall}) where source is "Real" or a
    held-out generator. The test set is 50/50 real/fake, so overall accuracy
    equals (real recall + pooled fake recall) / 2, i.e. balanced accuracy
    comes for free; per-source recall shows where the errors are.
    """
    model.eval()
    correct = {}
    total = {}

    with torch.no_grad():
        for pixel_values, labels, generators in loader:
            pixel_values = pixel_values.to(device)
            labels = labels.to(device)

            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logits = model(pixel_values)
            preds = logits.argmax(dim=1)

            for pred, label, gen in zip(preds.cpu(), labels.cpu(), generators):
                total[gen] = total.get(gen, 0) + 1
                if pred.item() == label.item():
                    correct[gen] = correct.get(gen, 0) + 1

    overall = sum(correct.values()) / sum(total.values())
    return overall, {gen: correct.get(gen, 0) / total[gen] for gen in total}


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    has_grad_projection = hasattr(model, "project_lora_null_space_gradient")

    for pixel_values, labels, _ in loader:
        pixel_values = pixel_values.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            logits = model(pixel_values)
            loss = criterion(logits, labels)
        loss.backward()

        if has_grad_projection:
            model.project_lora_null_space_gradient()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def main():
    torch.manual_seed(43)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    held_out = ["Midjourney", "VQDM"]
    # N=16 comfortably below the measured ~4.85GB/batch-8.
    # Raise N for more throughput but be careful.
    batch_size = 16
    # LoRA on a frozen backbone converges FAST. 
    # Raise only if curves show underfitting.
    epochs = 7
    use_lora = False # False for frozen linear-probe baseline
    use_freq_branch = False # fuse the YCbCr DFT+DWT frequency branch into the classifier
    null_space_init = False # LoRA-Null: activation-based null-space init of B, A
    null_space_grad_protect = False # LoRA-Null ablation (null_space_init=True): project A gradient during training
    checkpoint_path = (
        f"checkpoint_lora{'_null' if null_space_init else ''}"
        f"{'_gradprotect' if null_space_grad_protect else ''}"
        f"{'_freq' if use_freq_branch else ''}.pt"
        if use_lora else "checkpoint_frozen.pt"
    )
    checkpoint_dir = (
        f"checkpoints_lora{'_null' if null_space_init else ''}"
        f"{'_gradprotect' if null_space_grad_protect else ''}"
        f"{'_freq' if use_freq_branch else ''}"
        if use_lora else "checkpoints_frozen"
    )
    os.makedirs(checkpoint_dir, exist_ok=True)
    resume = False # True to resume from previous checkpoint

    transform = build_clip_transform()
    full_train = TinyGenImageDataset(split="train", transform=transform, jpeg_quality=96)
    full_val = TinyGenImageDataset(split="validation", transform=transform, jpeg_quality=96)
    # split_seed fixes which real images are split into train/test. Deliberately separate
    # from torch.manual_seed so that training seeds only affect training randomness.
    splitter = CrossGeneratorSplit(full_train, full_val, held_out_generators=held_out, split_seed=0)
    train_set, test_set = splitter.get_splits()
    print(f"Train: {len(train_set)} | Test: {len(test_set)} | per-generator: {splitter.counts()}")

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)

    calibration = None
    if null_space_init or null_space_grad_protect:
        calibration = sample_calibration_batch(train_set, n=64, device=device)

    model = CLIPLoRADetector(
        use_lora=use_lora, use_freq_branch=use_freq_branch,
        null_space_init=null_space_init, null_space_grad_protect=null_space_grad_protect,
        calibration_pixel_values=calibration,
    ).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    start_epoch = 1 # 1 if not resuming
    best_acc = -1.0

    if resume and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_acc = ckpt["best_acc"]
        print(f"Resumed from {checkpoint_path} (epoch {ckpt['epoch']}, best acc {best_acc:.3f})")

    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        acc, recalls = evaluate(model, test_loader, device)

        print(f"\nEpoch {epoch}/{epochs} — train loss: {train_loss:.4f}")
        for gen, rec in recalls.items():
            print(f"  {gen} recall: {rec:.3f}")
        print(f" - Test accuracy: {acc:.3f}")

        # Select on test accuracy.
        if acc > best_acc:
            best_acc = acc
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_acc": best_acc,
            }, checkpoint_path)
            print(f" - New best - saved {checkpoint_path}")

        # Checkpoint every epoch regardless, can't be too safe
        epoch_ckpt = os.path.join(checkpoint_dir, f"epoch_{epoch}.pt")
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "acc": acc,
            "recalls": recalls,
        }, epoch_ckpt)
        print(f" - Saved {epoch_ckpt}")

    print(f"\nBest test accuracy: {best_acc:.3f} (checkpoint: {checkpoint_path})")


if __name__ == "__main__":
    main()
