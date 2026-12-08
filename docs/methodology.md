# Methodology

## SwinIR — Image Enhancement

### Architecture
SwinIR uses a Swin Transformer backbone with:
- Patch embedding via convolution
- Residual Swin Transformer Blocks (RSTBs) with window-based self-attention
- Shifted window mechanism for cross-window connection
- Pixel-shuffle upsampling for super-resolution tasks

### Tasks
| Task | Description | Upsampling | Checkpoint |
|------|-------------|-----------|-----------|
| classical_sr | Classical super-resolution (DIV2K) | PixelShuffle x2/x4 | 001_classicalSR_DIV2K |
| real_sr | Real-world super-resolution (BSRGAN degradation) | PixelShuffle x4 | 003_realSR_BSRGAN |
| denoise | Gaussian denoising | None | 004_grayDN_DFWB |
| jpeg | JPEG compression artifact removal | None | 006_CAR_DFWB |

Each task requires a specific pretrained checkpoint. One checkpoint does not handle all tasks.

### Inference
- Input normalized to [0, 1] and zero-centered using mean
- Tiled inference for large images with Gaussian-weighted blending
- Output clamped to [0, 1] and converted to uint8

## U-Net — Segmentation

### Architecture
Standard U-Net (Ronneberger et al., 2015):
- Encoder: 4 downsampling blocks (MaxPool + DoubleConv)
- Bottleneck: deepest feature representation
- Decoder: 4 upsampling blocks (ConvTranspose2d + concat skip + DoubleConv)
- Skip connections preserve spatial detail
- Output: single channel with sigmoid activation

### Training
- Loss: BCE + Dice combined loss
- Optimizer: Adam (lr=1e-4) with CosineAnnealing scheduler
- Augmentation: random horizontal flip
- Input: 320x320, ImageNet normalization
- Metrics: Dice, IoU, Precision, Recall, F1

### Inference
- Image resized to nearest multiple of 16
- Sigmoid output thresholded at configurable threshold (default 0.5)
- Mask resized back to original resolution
- Alpha channel applied for transparent PNG output

## Stable Diffusion — Background Generation

### Pipeline
HuggingFace `StableDiffusionInpaintPipeline`:
1. U-Net segments the image to identify foreground
2. Mask inverted: foreground=0 (preserve), background=255 (regenerate)
3. Mask dilated by 5x5 kernel for smooth boundary transitions
4. Image resized to 512x512 for SD compatibility
5. Pipeline generates background using text prompt
6. Output resized back to original resolution

### Parameters
- `num_inference_steps`: 5-50 (default 20)
- `guidance_scale`: 1.0-20.0 (default 7.5)
- `negative_prompt`: Optional text to avoid
- `seed`: Optional for reproducibility

### Limitations
- CPU inference is very slow (minutes per image)
- Requires significant memory
- Disabled by default; must be enabled in .env
