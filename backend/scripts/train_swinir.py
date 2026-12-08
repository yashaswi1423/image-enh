"""SwinIR training script (optional).

Trains a SwinIR model for a specific task (classical SR, denoising, etc.)
using a paired dataset.

Note: Training SwinIR requires substantial compute. Pretrained weights
are strongly recommended. This script is provided for completeness
and reproducibility.

Usage:
    python scripts/train_swinir.py --task classical_sr --data_dir data/processed --epochs 100
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from PIL import Image

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.config import settings
from app.models.swinir.architecture import SwinIR
from app.models.swinir.model import TASK_CONFIGS, custom_checkpoint_name


class SRDataset(Dataset):
    """Dataset for super-resolution training.

    Expected structure:
      data_dir/
        train/
          hr/  # High-resolution images
          lr/  # Low-resolution images (bicubic downsampled)
    """

    def __init__(self, data_dir: Path, split: str = "train", patch_size: int = 64, scale: int = 4):
        self.hr_dir = data_dir / split / "hr"
        self.lr_dir = data_dir / split / "lr"
        self.patch_size = patch_size
        self.scale = scale
        self.filenames = sorted(list(self.hr_dir.glob("*.png")) + list(self.hr_dir.glob("*.jpg")))

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        hr_path = self.filenames[idx]
        lr_path = self.lr_dir / hr_path.name

        hr = np.array(Image.open(hr_path).convert("RGB"), dtype=np.float32) / 255.0
        lr = np.array(Image.open(lr_path).convert("RGB"), dtype=np.float32) / 255.0

        # Random crop
        h, w, _ = lr.shape
        if h >= self.patch_size and w >= self.patch_size:
            y = np.random.randint(0, h - self.patch_size + 1)
            x = np.random.randint(0, w - self.patch_size + 1)
            lr_patch = lr[y : y + self.patch_size, x : x + self.patch_size]
            hr_y, hr_x = y * self.scale, x * self.scale
            hr_patch = hr[hr_y : hr_y + self.patch_size * self.scale, hr_x : hr_x + self.patch_size * self.scale]
        else:
            lr_patch = lr
            hr_patch = hr

        lr_tensor = torch.from_numpy(lr_patch).permute(2, 0, 1)
        hr_tensor = torch.from_numpy(hr_patch).permute(2, 0, 1)
        return lr_tensor, hr_tensor


def train(task: str, data_dir: Path, epochs: int = 100, batch_size: int = 4, lr: float = 2e-4,
          scale: int = 4, noise_level: int = 15):
    """Train SwinIR for the specified task (same hyper-parameters the app uses for inference)."""
    device = settings.get_device()
    config = TASK_CONFIGS[task]
    upscale = scale if config["needs_upscale"] else 1
    window = config["window_size"]
    patch = (64 // window) * window  # training patches must be a multiple of the window size

    model = SwinIR(
        upscale=upscale,
        in_chans=config["in_chans"],
        img_size=patch,
        window_size=window,
        img_range=config["img_range"],
        depths=config["depths"],
        embed_dim=config["embed_dim"],
        num_heads=config["num_heads"],
        mlp_ratio=config["mlp_ratio"],
        upsampler=config["upsampler"],
        resi_connection="1conv",
        task=task,
    ).to(device)

    train_ds = SRDataset(data_dir, "train", patch_size=patch, scale=upscale)
    if len(train_ds) == 0:
        print("ERROR: No training data. Prepare HR/LR pairs first.")
        sys.exit(1)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    optimizer = Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n = 0
        for lr_imgs, hr_imgs in train_loader:
            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)
            optimizer.zero_grad()
            outputs = model(lr_imgs)
            loss = criterion(outputs, hr_imgs)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1

        print(f"Epoch {epoch+1}/{epochs}: loss={total_loss/n:.6f}")

    variant = noise_level if task == "denoise" else upscale
    ckpt_path = settings.checkpoint_path / custom_checkpoint_name(task, variant)
    torch.save({"params": model.state_dict()}, ckpt_path)
    print(f"Checkpoint saved to: {ckpt_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="classical_sr", choices=list(TASK_CONFIGS.keys()))
    parser.add_argument("--data_dir", type=str, default=str(settings.resolve_path("../data/processed")))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--scale", type=int, default=4, choices=[2, 4])
    parser.add_argument("--noise_level", type=int, default=15, choices=[15, 25, 50],
                        help="Noise level the denoise model is trained for (used in the file name)")
    args = parser.parse_args()

    train(args.task, Path(args.data_dir), args.epochs, args.batch_size, args.lr, args.scale, args.noise_level)


if __name__ == "__main__":
    main()
