# Model Evaluation Report

## System Information

- **Date:** 2026-11-05
- **Device:** CPU (No CUDA available)
- **PyTorch:** 2.15.0
- **Python:** 3.14.3
- **OS:** Windows

## SwinIR Evaluation

### Test Configuration

| Parameter | Value |
|-----------|-------|
| Architecture | SwinIR-M (96-dim, 6 depths, 6 heads) |
| Window size | 8 |
| Tasks tested | Super-resolution (x4), Denoise, JPEG restoration |
| Checkpoint status | Not downloaded (architecture validated via random init) |

### Architecture Validation Results

| Test | Input | Output | Status |
|------|-------|--------|--------|
| Super-Resolution x4 | 1×3×64×64 | 1×3×256×256 | PASS |
| Super-Resolution x4 | 1×3×32×32 | 1×3×128×128 | PASS |
| Denoise (no upscale) | 1×3×64×64 | 1×3×64×64 | PASS |
| Denoise (arbitrary size) | 1×3×32×32 | 1×3×32×32 | PASS |

### Quantitative Metrics

**Status:** Quantitative metrics (PSNR, SSIM, MSE) require pretrained checkpoints and paired test datasets.  
To generate metrics, run:
```bash
python scripts/evaluate_models.py --task classical_sr --scale 4
```

Metrics will be computed against DIV2K or similar test sets when checkpoints are present.

## U-Net Segmentation Evaluation

### Test Configuration

| Parameter | Value |
|-----------|-------|
| Architecture | U-Net (64 base channels, 4 down/up blocks) |
| Input size | 320×320 (resized, multiples of 16) |
| Loss function | BCE + Dice |
| Checkpoint status | Not trained (architecture validated via random init) |

### Architecture Validation Results

| Test | Input | Output | Status |
|------|-------|--------|--------|
| Forward pass | 1×3×64×64 | 1×1×64×64 | PASS |
| Forward pass | 1×3×256×256 | 1×1×256×256 | PASS |
| Deterministic output (eval mode) | Same input → same output | | PASS |
| Output range | float32, single channel | | PASS |

### Quantitative Metrics

**Status:** Dice, IoU, Precision, Recall, and F1 require a trained checkpoint and test masks.  
To generate metrics after training:
```bash
python scripts/evaluate_models.py
```

## Stable Diffusion Evaluation

### Test Configuration

| Parameter | Value |
|-----------|-------|
| Pipeline | StableDiffusionInpaintPipeline |
| Model | runwayml/stable-diffusion-inpainting |
| Enabled | False (disabled in .env) |
| Device | CPU (would be very slow) |

### Evaluation Approach

Stable Diffusion background editing is inherently subjective:
- No ground-truth reference exists for generated backgrounds
- Foreground preservation measured via IoU between original and output masks
- Background consistency and prompt adherence evaluated through visual inspection
- CLIP score can measure prompt-image alignment when feasible

**Status:** Disabled. Enable via `SD_ENABLE=True` in `.env`. Requires significant compute.

## Backend API Tests

| Test | Status |
|------|--------|
| Health check endpoint | PASS |
| Models info endpoint | PASS |
| Root endpoint | PASS |
| History list endpoint | PASS |
| Image upload (PNG) | PASS |
| Image upload (JPG) | PASS |
| Image upload (WEBP) | PASS |
| Invalid file extension rejection | PASS |
| Corrupted image rejection | PASS |
| SwinIR architecture (SR x4) | PASS |
| SwinIR architecture (denoise) | PASS |
| U-Net architecture load | PASS |
| U-Net forward consistency | PASS |
| U-Net output range | PASS |
| Pipeline endpoint (404 for missing file) | PASS |
| Pipeline request schema validation | PASS |
| SD disabled by default (503) | PASS |
| Background service import | PASS |

**Total: 19/19 tests passed**

## Frontend Build

| Test | Status |
|------|--------|
| TypeScript compilation | PASS |
| Vite production build | PASS |
| Bundle size | 298 KB (91.7 KB gzipped) |

## Limitations

1. **No CUDA:** CPU-only environment. Stable Diffusion would be extremely slow.
2. **No pretrained SwinIR checkpoints:** Architecture validated but no inference quality metrics available.
3. **No trained U-Net:** Segmentation results would not be meaningful without training.
4. **Stable Diffusion disabled:** Requires significant memory and is disabled by default.
5. **Evaluation metrics:** Quantitative metrics require checkpoints and test datasets.

## How to Generate Full Metrics

1. Download SwinIR weights: `python scripts/download_weights.py`
2. Train U-Net: `python scripts/train_unet.py --epochs 50`
3. Prepare test datasets in `data/processed/test/`
4. Run evaluation: `python scripts/evaluate_models.py`
5. Report is generated at `docs/evaluation_report.md`
