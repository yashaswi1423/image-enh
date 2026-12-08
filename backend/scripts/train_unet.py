"""U-Net training script for binary segmentation.

Trains a U-Net model for foreground/background segmentation using a
paired image-mask dataset (e.g., DUTS, ECSSD, or a human segmentation dataset).

Usage:
    python scripts/train_unet.py --data_dir data/processed --epochs 50

The trained checkpoint is saved to models/checkpoints/unet_segmentation.pth.
"""

import os
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from PIL import Image
import torchvision.transforms.functional as TF

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.config import settings
from app.models.unet.architecture import UNet


class SegmentationDataset(Dataset):
    """Dataset for paired image-mask segmentation training."""

    def __init__(self, data_dir: Path, split: str = "train", target_size: int = 320):
        self.img_dir = data_dir / split / "images"
        self.mask_dir = data_dir / split / "masks"
        self.target_size = target_size
        self.filenames = sorted(list(self.img_dir.glob("*.jpg")) + list(self.img_dir.glob("*.png")))

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        img_path = self.filenames[idx]
        mask_name = img_path.stem + ".png"
        mask_path = self.mask_dir / mask_name

        image = Image.open(img_path).convert("RGB").resize((self.target_size, self.target_size), Image.BILINEAR)
        mask = Image.open(mask_path).convert("L").resize((self.target_size, self.target_size), Image.NEAREST)

        image = TF.to_tensor(image)
        # Normalise with ImageNet stats
        image = TF.normalize(image, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        mask = torch.from_numpy(np.array(mask, dtype=np.float32) / 255.0).unsqueeze(0)

        # Random horizontal flip for augmentation (train only)
        if torch.rand(1).item() > 0.5 and self.img_dir.parent.name == "train":
            image = torch.flip(image, dims=[2])
            mask = torch.flip(mask, dims=[2])

        return image, mask


class DiceLoss(nn.Module):
    """Soft Dice loss for segmentation."""

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        intersection = (pred_flat * target_flat).sum()
        return 1.0 - (2.0 * intersection + self.smooth) / (pred_flat.sum() + target_flat.sum() + self.smooth)


class BCEDiceLoss(nn.Module):
    """Combined BCE + Dice loss."""

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, pred, target):
        return self.bce(pred, target) + self.dice(pred, target)


def calculate_metrics(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
    """Calculate Dice coefficient and IoU."""
    pred_bin = (torch.sigmoid(pred) > threshold).float()
    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum() - intersection
    dice = (2.0 * intersection + 1e-6) / (pred_bin.sum() + target.sum() + 1e-6)
    iou = (intersection + 1e-6) / (union + 1e-6)
    return dice.item(), iou.item()


def train(
    data_dir: Path,
    epochs: int = 50,
    batch_size: int = 4,
    lr: float = 1e-4,
    target_size: int = 320,
):
    """Train the U-Net model."""
    device = settings.get_device()
    print(f"Device: {device}")
    print(f"Data directory: {data_dir}")

    # Datasets
    train_ds = SegmentationDataset(data_dir, "train", target_size)
    val_ds = SegmentationDataset(data_dir, "validation", target_size)

    if len(train_ds) == 0:
        print("ERROR: No training data found. Run prepare_dataset.py first.")
        sys.exit(1)

    print(f"Train samples: {len(train_ds)}, Validation samples: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Model
    model = UNet(in_channels=3, out_channels=1, base_channels=64).to(device)
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = BCEDiceLoss()

    # Training loop
    best_val_dice = 0.0
    ckpt_path = settings.checkpoint_path / settings.unet_checkpoint
    settings.checkpoint_path.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_dice = 0.0
        train_iou = 0.0
        n_batches = 0

        for batch_idx, (images, masks) in enumerate(train_loader):
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            dice, iou = calculate_metrics(outputs, masks)
            train_loss += loss.item()
            train_dice += dice
            train_iou += iou
            n_batches += 1

            if batch_idx % 10 == 0:
                print(f"  Epoch {epoch+1}/{epochs} Batch {batch_idx}/{len(train_loader)}: loss={loss.item():.4f} dice={dice:.4f}")

        train_loss /= n_batches
        train_dice /= n_batches
        train_iou /= n_batches

        # Validation
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        val_iou = 0.0
        n_val = 0

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                dice, iou = calculate_metrics(outputs, masks)
                val_loss += loss.item()
                val_dice += dice
                val_iou += iou
                n_val += 1

        if n_val > 0:
            val_loss /= n_val
            val_dice /= n_val
            val_iou /= n_val

        scheduler.step()

        print(
            f"Epoch {epoch+1}/{epochs}: "
            f"train_loss={train_loss:.4f} train_dice={train_dice:.4f} train_iou={train_iou:.4f} | "
            f"val_loss={val_loss:.4f} val_dice={val_dice:.4f} val_iou={val_iou:.4f}"
        )

        # Save best model
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "val_dice": val_dice,
                    "val_iou": val_iou,
                },
                ckpt_path,
            )
            print(f"  -> New best model saved (val_dice={val_dice:.4f})")

    print(f"\nTraining complete. Best validation Dice: {best_val_dice:.4f}")
    print(f"Checkpoint saved to: {ckpt_path}")


def main():
    parser = argparse.ArgumentParser(description="Train U-Net for segmentation")
    parser.add_argument("--data_dir", type=str, default=str(settings.resolve_path("../data/processed")))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--target_size", type=int, default=320)
    args = parser.parse_args()

    train(
        data_dir=Path(args.data_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        target_size=args.target_size,
    )


if __name__ == "__main__":
    main()
