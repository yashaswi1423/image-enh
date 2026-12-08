"""Model evaluation script.

Evaluates SwinIR and U-Net on test datasets using standard metrics:
  - SwinIR: PSNR, SSIM, MSE, LPIPS (if available)
  - U-Net: Dice, IoU, Precision, Recall, F1

Results are saved to docs/evaluation_report.md.

Usage:
    python scripts/evaluate_models.py --data_dir data/processed
"""

import os
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.config import settings

# Evaluation should measure SwinIR itself, not the CPU size guard's classical fallback
settings.swinir_cpu_max_pixels = 0
from app.models.swinir.model import swinir_model
from app.models.unet.model import unet_model
from app.models.unet.architecture import UNet


def evaluate_swinir(test_dir: Path, task: str = "classical_sr", scale: int = 4):
    """Evaluate SwinIR on a test dataset with HR/LR pairs.

    Returns dict of average metrics.
    """
    hr_dir = test_dir / "hr"
    lr_dir = test_dir / "lr"

    if not hr_dir.exists() or not lr_dir.exists():
        print(f"  No test data found at {test_dir}")
        return None

    hr_files = sorted(list(hr_dir.glob("*.png")) + list(hr_dir.glob("*.jpg")))
    if not hr_files:
        print(f"  No test images found in {hr_dir}")
        return None

    psnr_scores = []
    ssim_scores = []
    mse_scores = []
    times = []

    for hr_path in hr_files:
        lr_path = lr_dir / hr_path.name
        if not lr_path.exists():
            continue

        hr = np.array(Image.open(hr_path).convert("RGB"))
        lr = np.array(Image.open(lr_path).convert("RGB"))

        start = time.time()
        output, _ = swinir_model.enhance(Image.fromarray(lr), task=task, scale=scale)
        elapsed = time.time() - start

        output_np = np.array(output.convert("RGB"))

        # Resize output to match HR if needed
        if output_np.shape[:2] != hr.shape[:2]:
            output_np = np.array(output.resize((hr.shape[1], hr.shape[0]), Image.BILINEAR).convert("RGB"))

        p = psnr(hr, output_np, data_range=255)
        s = ssim(hr, output_np, channel_axis=2, data_range=255)
        m = np.mean((hr.astype(np.float64) - output_np.astype(np.float64)) ** 2)

        psnr_scores.append(p)
        ssim_scores.append(s)
        mse_scores.append(m)
        times.append(elapsed)

    return {
        "task": task,
        "scale": scale,
        "num_images": len(psnr_scores),
        "psnr_mean": float(np.mean(psnr_scores)) if psnr_scores else 0,
        "ssim_mean": float(np.mean(ssim_scores)) if ssim_scores else 0,
        "mse_mean": float(np.mean(mse_scores)) if mse_scores else 0,
        "time_mean_seconds": float(np.mean(times)) if times else 0,
    }


def evaluate_unet(test_dir: Path):
    """Evaluate U-Net on a test dataset with image/mask pairs.

    Returns dict of average metrics.
    """
    img_dir = test_dir / "images"
    mask_dir = test_dir / "masks"

    if not img_dir.exists() or not mask_dir.exists():
        print(f"  No test data found at {test_dir}")
        return None

    img_files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
    if not img_files:
        print(f"  No test images found in {img_dir}")
        return None

    dice_scores = []
    iou_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []

    for img_path in img_files:
        mask_name = img_path.stem + ".png"
        mask_path = mask_dir / mask_name
        if not mask_path.exists():
            continue

        gt_mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32) / 255.0
        gt_bin = (gt_mask > 0.5).astype(np.float32)

        image = Image.open(img_path).convert("RGB")
        pred_mask, _, _ = unet_model.segment(image, threshold=0.5)
        pred_bin = (pred_mask > 127).astype(np.float32)

        # Metrics
        tp = np.sum(pred_bin * gt_bin)
        fp = np.sum(pred_bin * (1 - gt_bin))
        fn = np.sum((1 - pred_bin) * gt_bin)

        dice = (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)
        iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)
        precision = (tp + 1e-6) / (tp + fp + 1e-6)
        recall = (tp + 1e-6) / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)

        dice_scores.append(dice)
        iou_scores.append(iou)
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

    return {
        "num_images": len(dice_scores),
        "dice_mean": float(np.mean(dice_scores)) if dice_scores else 0,
        "iou_mean": float(np.mean(iou_scores)) if iou_scores else 0,
        "precision_mean": float(np.mean(precision_scores)) if precision_scores else 0,
        "recall_mean": float(np.mean(recall_scores)) if recall_scores else 0,
        "f1_mean": float(np.mean(f1_scores)) if f1_scores else 0,
    }


def generate_report(swinir_results, unet_results, output_path: Path):
    """Generate a markdown evaluation report."""
    lines = [
        "# Model Evaluation Report",
        "",
        "## System Information",
        f"- **Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Device**: {settings.get_device()}",
        f"- **PyTorch**: {torch.__version__}",
        "",
    ]

    if swinir_results:
        lines.extend([
            "## SwinIR Evaluation",
            "",
            f"- **Task**: {swinir_results['task']}",
            f"- **Scale**: x{swinir_results['scale']}",
            f"- **Test Images**: {swinir_results['num_images']}",
            f"- **PSNR (mean)**: {swinir_results['psnr_mean']:.4f} dB",
            f"- **SSIM (mean)**: {swinir_results['ssim_mean']:.4f}",
            f"- **MSE (mean)**: {swinir_results['mse_mean']:.4f}",
            f"- **Avg Time**: {swinir_results['time_mean_seconds']:.3f} s",
            "",
        ])

    if unet_results:
        lines.extend([
            "## U-Net Segmentation Evaluation",
            "",
            f"- **Test Images**: {unet_results['num_images']}",
            f"- **Dice (mean)**: {unet_results['dice_mean']:.4f}",
            f"- **IoU (mean)**: {unet_results['iou_mean']:.4f}",
            f"- **Precision (mean)**: {unet_results['precision_mean']:.4f}",
            f"- **Recall (mean)**: {unet_results['recall_mean']:.4f}",
            f"- **F1 (mean)**: {unet_results['f1_mean']:.4f}",
            "",
        ])

    lines.extend([
        "## Limitations",
        "",
        "- Results depend on the quality and diversity of the test dataset.",
        "- CPU-only inference is significantly slower than GPU.",
        "- SwinIR results require appropriate pretrained checkpoints for each task.",
        "- U-Net results require a trained checkpoint; random weights produce inaccurate masks.",
        "- Stable Diffusion evaluation is subjective (no ground-truth for prompt-based editing).",
        "",
    ])

    report_text = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")
    print(f"Report saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=str(settings.resolve_path("../data/processed")))
    parser.add_argument("--task", type=str, default="classical_sr")
    parser.add_argument("--scale", type=int, default=4)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    print("=" * 60)
    print("Model Evaluation")
    print("=" * 60)

    # Evaluate SwinIR
    print("\nEvaluating SwinIR...")
    sr_test_dir = data_dir / "test" if (data_dir / "test" / "hr").exists() else data_dir
    swinir_results = None
    try:
        swinir_results = evaluate_swinir(sr_test_dir, task=args.task, scale=args.scale)
        if swinir_results:
            print(f"  PSNR: {swinir_results['psnr_mean']:.4f}")
            print(f"  SSIM: {swinir_results['ssim_mean']:.4f}")
    except Exception as e:
        print(f"  SwinIR evaluation skipped: {e}")

    # Evaluate U-Net
    print("\nEvaluating U-Net...")
    unet_test_dir = data_dir / "test"
    unet_results = None
    try:
        unet_results = evaluate_unet(unet_test_dir)
        if unet_results:
            print(f"  Dice: {unet_results['dice_mean']:.4f}")
            print(f"  IoU: {unet_results['iou_mean']:.4f}")
    except Exception as e:
        print(f"  U-Net evaluation skipped: {e}")

    # Generate report
    # (resolve_path creates directories, so it must not be used for a file path)
    report_path = Path(__file__).resolve().parent.parent.parent / "docs" / "evaluation_report.md"
    generate_report(swinir_results, unet_results, report_path)


if __name__ == "__main__":
    main()
