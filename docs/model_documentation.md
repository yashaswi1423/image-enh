# Model Documentation

## SwinIR

**Paper:** SwinIR: Image Restoration Using Swin Transformer (Liang et al., ICCVW 2021)  
**Repository:** https://github.com/JingyunLiang/SwinIR  
**License:** Apache 2.0

### Architecture Details

SwinIR adapts the Swin Transformer for image restoration tasks:

- **Patch Embedding**: Conv2d(3x3) converts input to feature embeddings
- **RSTB Blocks**: Residual Swin Transformer Blocks with:
  - Window-based multi-head self-attention (W-MSA)
  - Shifted window attention (SW-MSA) for cross-window connection
  - Relative position bias
  - MLP with GELU activation
- **Residual Connection**: Conv2d after transformer blocks with residual
- **Upsampling**: PixelShuffle for super-resolution tasks

### Configuration Parameters

| Parameter | Value |
|-----------|-------|
| Embed dim | 96 (M) or 180 (L) |
| Depths | [6, 6, 6, 6, 6, 6] |
| Num heads | [6, 6, 6, 6, 6, 6] |
| Window size | 8 |
| MLP ratio | 4 |
| Image range | 1.0 |

### Checkpoints

| Task | Checkpoint | Training Data |
|------|-----------|---------------|
| Classical SR x2 | 001_classicalSR_DIV2K_s2w48 | DIV2K |
| Classical SR x4 | 001_classicalSR_DIV2K_s4w48 | DIV2K |
| Real SR x4 | 003_realSR_BSRGAN_DFO | BSRGAN degradation |
| Denoise (noise=15) | 004_grayDN_DFWB | DFWB |
| JPEG (quality=10) | 006_CAR_DFWB | DFWB |

## U-Net

**Paper:** U-Net: Convolutional Networks for Biomedical Image Segmentation (Ronneberger et al., MICCAI 2015)

### Architecture

```
Input (3, H, W)
  ├── DoubleConv(3→64) ───────────────────────────── skip ──┐
  ├── Down(64→128) ─────────────────────────────── skip ──┐│
  ├── Down(128→256) ───────────────────────────── skip ──┐││
  ├── Down(256→512) ──────────────────────────── skip ──┐│││
  ├── Down(512→1024)                                       ││││
  ├── Up(1024→512) + skip(x4) ──────────────────────────────┘│││
  ├── Up(512→256) + skip(x3) ────────────────────────────────┘││
  ├── Up(256→128) + skip(x2) ─────────────────────────────────┘│
  ├── Up(128→64) + skip(x1) ───────────────────────────────────┘
  └── Conv2d(64→1) → Sigmoid → Binary Mask
```

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Input size | 320×320 |
| Base channels | 64 |
| Loss | BCE + Dice |
| Optimizer | Adam (lr=1e-4) |
| Scheduler | CosineAnnealing |
| Augmentation | Horizontal flip |
| Normalization | ImageNet stats |

### Evaluation Metrics

- **Dice Coefficient**: 2|A∩B| / (|A|+|B|)
- **IoU (Jaccard)**: |A∩B| / |A∪B|
- **Precision**: TP / (TP+FP)
- **Recall**: TP / (TP+FN)
- **F1**: 2·P·R / (P+R)

## Stable Diffusion

**Model:** Stable Diffusion Inpainting (Hugging Face Diffusers)  
**Pipeline:** `StableDiffusionInpaintPipeline`

### How It Works

1. The segmentation mask from U-Net identifies the foreground
2. The mask is inverted (background areas marked for regeneration)
3. The mask is dilated to smooth boundary transitions
4. The image and mask are resized to 512×512
5. The diffusion model denoises a latent representation conditioned on:
   - The original image (preserved regions)
   - The mask (where to paint)
   - The text prompt (what to generate)
6. The output is resized back to original dimensions

### Parameters

| Parameter | Default | Range | Effect |
|-----------|---------|-------|--------|
| num_inference_steps | 20 | 5-50 | More steps = higher quality, slower |
| guidance_scale | 7.5 | 1-20 | Higher = more prompt adherence |
| negative_prompt | "" | text | What to avoid in generation |
| seed | None | int | Reproducibility |

### Limitations

- CPU inference: 2-10 minutes per image (no GPU)
- GPU inference: 10-30 seconds (recommended)
- Memory: ~4GB model download on first use
- Background quality depends on prompt specificity
