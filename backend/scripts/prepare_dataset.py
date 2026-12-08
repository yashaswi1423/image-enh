"""Dataset preparation script for U-Net segmentation training.

Prepares a segmentation dataset (e.g., DUTS or a human segmentation dataset)
for training by:
  1. Organising images and masks into train/val/test splits
  2. Resizing to the target input size
  3. Applying augmentation (flips, rotation)

Usage:
    python scripts/prepare_dataset.py --raw_dir data/raw/duts --output_dir data/processed
"""

import os
import sys
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.config import settings


def split_dataset(raw_dir: Path, output_dir: Path, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    """Split a dataset into train/validation/test.

    Expected raw_dir structure:
      raw_dir/
        images/    # RGB images
        masks/     # Binary masks (0=background, 255=foreground)

    Output structure:
      output_dir/
        train/
          images/  masks/
        validation/
          images/  masks/
        test/
          images/  masks/
    """
    random.seed(seed)

    images_dir = raw_dir / "images"
    masks_dir = raw_dir / "masks"

    if not images_dir.exists() or not masks_dir.exists():
        print(f"ERROR: Expected {images_dir} and {masks_dir} to exist.")
        sys.exit(1)

    image_files = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
    print(f"Found {len(image_files)} images in {images_dir}")

    # Shuffle and split
    random.shuffle(image_files)
    n = len(image_files)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": image_files[:n_train],
        "validation": image_files[n_train : n_train + n_val],
        "test": image_files[n_train + n_val :],
    }

    for split_name, files in splits.items():
        img_out = output_dir / split_name / "images"
        mask_out = output_dir / split_name / "masks"
        img_out.mkdir(parents=True, exist_ok=True)
        mask_out.mkdir(parents=True, exist_ok=True)

        for img_path in files:
            # Find corresponding mask (same name, .png)
            mask_name = img_path.stem + ".png"
            mask_path = masks_dir / mask_name
            if not mask_path.exists():
                print(f"  WARNING: No mask found for {img_path.name}, skipping.")
                continue

            # Copy image and mask
            img = Image.open(img_path).convert("RGB")
            mask = Image.open(mask_path).convert("L")

            img.save(img_out / img_path.name)
            mask.save(mask_out / mask_name)

        print(f"  {split_name}: {len(list(img_out.iterdir()))} images")

    print("Dataset preparation complete.")


def main():
    parser = argparse.ArgumentParser(description="Prepare segmentation dataset")
    parser.add_argument("--raw_dir", type=str, default=str(settings.resolve_path("../data/raw/duts")),
                        help="Directory containing images/ and masks/ subfolders")
    parser.add_argument("--output_dir", type=str, default=str(settings.resolve_path("../data/processed")),
                        help="Output directory for split dataset")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_dataset(
        Path(args.raw_dir),
        Path(args.output_dir),
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.seed,
    )


if __name__ == "__main__":
    main()
