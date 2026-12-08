# Installation Guide

## Prerequisites

- **Python** 3.10 or higher
- **Node.js** 18 or higher with npm
- **Git**
- (Optional) NVIDIA GPU with CUDA for faster inference

## Step 1: Clone the Repository

```bash
git clone <repository-url>
cd image-enhancement-system
```

## Step 2: Backend Setup

### Install Python Dependencies

```bash
cd backend
pip install -r requirements.txt
```

### Configure Environment

```bash
cp .env.example .env
```

Edit `.env` as needed. Key settings:
- `DEVICE=auto` — uses CUDA if available, otherwise CPU
- `SD_ENABLE=False` — set to `True` to enable Stable Diffusion
- `SWINIR_TASK=real_sr` — default enhancement task

### Download Model Weights

**SwinIR (required for enhancement):**
```bash
python scripts/download_weights.py
```
This downloads pretrained SwinIR checkpoints to `models/checkpoints/`.

**U-Net (required for accurate segmentation):**
Train the model using:
```bash
# Prepare dataset (e.g., DUTS)
python scripts/prepare_dataset.py --raw_dir ../data/raw/duts --output_dir ../data/processed

# Train
python scripts/train_unet.py --data_dir ../data/processed --epochs 50
```
Or place a trained checkpoint at `models/checkpoints/unet_segmentation.pth`.

**Stable Diffusion (optional, downloaded automatically):**
Weights are downloaded from HuggingFace Hub on first use when `SD_ENABLE=True`.

### Start the Backend

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Verify: Open `http://localhost:8000/docs` for Swagger UI.

## Step 3: Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

## Step 4: Run Tests

```bash
cd backend
python -m pytest tests/ -v
```

## Step 5: Production Build (Frontend)

```bash
cd frontend
npm run build
```

Output is in `frontend/dist/`.

## Troubleshooting

### Import errors with torch
Ensure PyTorch is installed correctly:
```bash
python -c "import torch; print(torch.__version__)"
```

### CUDA not available
Install CUDA-enabled PyTorch:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Stable Diffusion fails to load
- Ensure `SD_ENABLE=True` in `.env`
- First download is large (~4GB)
- CPU inference is very slow; GPU recommended

### Port already in use
Change the port in `.env` (`PORT=8000`) or use:
```bash
python -m uvicorn app.main:app --port 8001
```
