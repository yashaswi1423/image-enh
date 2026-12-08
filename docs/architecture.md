# System Architecture

## Overview

The Image Enhancement System follows a three-tier architecture:

1. **Frontend** — React SPA with Tailwind CSS
2. **Backend** — Python FastAPI REST server
3. **AI/ML Layer** — PyTorch-based model inference services

## Component Diagram

```
┌─────────────────────────────────────────────────────┐
│                    Frontend (React)                    │
│  Dashboard | Enhancement | BG Removal | BG Editor     │
│  Workflow | History | Models | Evaluation | Settings  │
└────────────────────────┬────────────────────────────┘
                         │ HTTP (Axios)
┌────────────────────────┴────────────────────────────┐
│                Backend (FastAPI)                      │
│  ┌─────────┐ ┌──────────┐ ┌──────────┐ ┌───────────┐  │
│  │ Images  │ │ Enhance  │ │ Segment  │ │ Background│  │
│  │ Routes  │ │ Routes   │ │ Routes   │ │ Routes    │  │
│  └────┬────┘ └────┬─────┘ └────┬─────┘ └─────┬─────┘  │
│       │           │            │              │        │
│  ┌────┴───────────┴────────────┴──────────────┴─────┐ │
│  │              Service Layer                        │ │
│  │  EnhancementService | SegmentationService         │ │
│  │  BackgroundService   | PipelineService            │ │
│  └────┬──────────┬─────────────┬────────────────────┘ │
│       │          │             │                       │
│  ┌────┴────┐ ┌───┴────┐ ┌─────┴──────┐                 │
│  │ SwinIR  │ │ U-Net  │ │ Stable Diff│                 │
│  │ Model   │ │ Model  │ │ Model      │                 │
│  └─────────┘ └────────┘ └───────────┘                 │
│  ┌─────────────────────────────────────────────────┐  │
│  │  SQLite Database (Processing History)           │  │
│  └─────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────┘
```

## Data Flow

### Image Enhancement Flow
1. User uploads image → `POST /api/v1/images/upload`
2. Backend validates, saves to `storage/uploads/`, records in DB
3. User requests enhancement → `POST /api/v1/enhance/super-resolution`
4. EnhancementService loads SwinIR model (lazy, cached)
5. SwinIR runs tiled inference → output saved to `storage/outputs/`
6. Result URL returned to frontend, record saved in DB

### Background Replacement Flow
1. User uploads image
2. U-Net segments foreground → produces binary mask
3. Mask is inverted (background = paint area)
4. Image + mask + prompt sent to Stable Diffusion inpainting
5. SD generates new background, preserving foreground
6. Output saved and returned

### Pipeline Flow
1. Upload → (optional) SwinIR enhancement → (optional) U-Net segmentation → (optional) SD background → output

## Key Design Decisions

- **Lazy model loading**: Models load only when first needed, then cached
- **Tiled inference**: Large images are processed in overlapping tiles for SwinIR
- **Async jobs**: Stable Diffusion runs in background threads with polling
- **SQLite**: Simple, file-based database suitable for academic projects
- **Path safety**: All file access validated against base directories
