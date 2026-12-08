# Image Enhancement Using Deep Learning Models

**Project Code:** 22CSE65 – Project Phase 1  
**Institution:** New Horizon College of Engineering, Bengaluru  
**Department:** Computer Science and Engineering  
**Guide:** Mr. M. Vinayaka, Assistant Professor, CSE, NHCE  

**Team:**
- P M Mohammed Rayyan – 1NH23CS177
- P Madhav – 1NH23CS178
- Preetham S – 1NH23CS192

---

## Overview

An AI-powered image enhancement platform that combines three deep learning architectures:

1. **SwinIR** – Swin Transformer for image restoration (super-resolution, denoising, JPEG artifact removal)
2. **U-Net** – Encoder-decoder with skip connections for foreground/background segmentation
3. **Stable Diffusion** – Latent diffusion model for prompt-based background generation via inpainting

## Architecture

```
Frontend:  React + Vite + TypeScript + Tailwind CSS
Backend:   Python FastAPI + SQLAlchemy + SQLite
AI/ML:     PyTorch + Hugging Face Diffusers + OpenCV + Pillow
```

## Quick Start

### Prerequisites

- Python 3.10+ 
- Node.js 18+ and npm
- (Optional) CUDA-enabled GPU for faster inference

### Backend Setup

```bash
cd backend
pip install -r requirements.txt

# Configure environment
cp .env.example .env

# (Optional) Download pretrained weights: SwinIR + U2Net (~900 MB)
python scripts/download_weights.py
# ...or only some of them, e.g.:  python scripts/download_weights.py --only sr u2net
# Without weights the app still works using classical fallbacks
# (Lanczos / bilateral filter / unsharp mask / GrabCut).

# Start the server
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

The frontend runs on `http://localhost:5174` and the backend on `http://localhost:8000`
(the Vite dev server proxies `/api` to the backend).

### Performance notes (CPU-only computers)

- **Super-resolution** picks its engine automatically: SwinIR for small images, the ~20× faster
  Real-ESRGAN compact model for larger ones (`SWINIR_AUTO_MAX_PIXELS`). Choose *Full HD* or *4K UHD*
  on the Enhancement page; a 960×540 photo becomes 4K in about 20–30 s on a laptop CPU.
- **AI background editing** (`SD_MODE=auto`) uses full Stable Diffusion inpainting with a GPU or
  ≥ 5 GB of free RAM, and otherwise the compressed BK-SDM-Tiny model (~1.8 GB). In both modes the
  original subject is pasted back at full resolution. Expect 1–5 minutes per image on a CPU; closing
  other programs to free memory makes it much faster. The model is unloaded after
  `SD_IDLE_UNLOAD_SECONDS` of inactivity.
- Keep `SD_CPU_DTYPE=float32`: CPUs without native bfloat16 support run bf16 hundreds of times slower.
- Put large downloads on a drive with free space: `MODEL_CHECKPOINT_DIR` (weights) and
  `SD_CACHE_DIR` (Stable Diffusion).

### Running tests

```bash
cd backend
python -m pytest
```  
API docs are available at `http://localhost:8000/docs`.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/images/upload` | Upload an image |
| POST | `/api/v1/enhance/super-resolution` | SwinIR super-resolution |
| POST | `/api/v1/enhance/denoise` | SwinIR denoising |
| POST | `/api/v1/enhance/restore` | SwinIR JPEG restoration |
| POST | `/api/v1/segment` | U-Net segmentation |
| POST | `/api/v1/background/remove` | Background removal |
| POST | `/api/v1/background/generate` | Stable Diffusion background generation (async) |
| GET | `/api/v1/background/status/{job_id}` | Poll SD job status |
| POST | `/api/v1/pipeline/process` | Full pipeline |
| GET | `/api/v1/history` | List processing history |
| GET | `/api/v1/history/{id}` | Get history record |
| DELETE | `/api/v1/history/{id}` | Delete history record |
| GET | `/api/v1/models` | List AI models and status |
| GET | `/api/v1/health` | Health check |
| GET | `/api/v1/results/{filename}` | Serve processed result |

## Model Weights

### SwinIR
Download pretrained weights from the [official repository](https://github.com/JingyunLiang/SwinIR):
```bash
python scripts/download_weights.py
```
Place `.pth` files in `models/checkpoints/`.

### U-Net
Train using:
```bash
python scripts/prepare_dataset.py --raw_dir data/raw/duts --output_dir data/processed
python scripts/train_unet.py --data_dir data/processed --epochs 50
```
Or place a trained checkpoint at `models/checkpoints/unet_segmentation.pth`.

### Stable Diffusion
Weights are downloaded automatically by Hugging Face Diffusers on first use.  
Enable in `.env`: `SD_ENABLE=True`

## Testing

```bash
cd backend
python -m pytest tests/ -v
```

## Project Structure

```
image-enhancement-system/
├── frontend/          React + TypeScript frontend
├── backend/           FastAPI + PyTorch backend
│   ├── app/           Application code
│   │   ├── api/       REST routes
│   │   ├── core/      Config and security
│   │   ├── models/    AI model implementations
│   │   ├── services/  Business logic
│   │   ├── schemas/  Pydantic schemas
│   │   └── database/ SQLAlchemy models
│   ├── scripts/      Training and evaluation scripts
│   └── tests/        Automated tests
├── data/             Dataset directories
├── models/           Model checkpoints
├── storage/          Uploads and outputs
└── docs/             Documentation
```

## Configuration

All settings are in `backend/.env`. See `.env.example` for all options.

Key settings:
- `DEVICE`: auto, cpu, or cuda
- `SD_ENABLE`: Enable/disable Stable Diffusion
- `SWINIR_TASK`: Default enhancement task
- `MAX_UPLOAD_SIZE_MB`: Upload size limit

## License

This project is for academic purposes. Model weights retain their original licenses.
