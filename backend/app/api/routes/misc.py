"""Misc routes: models info, health check, results serving."""

import logging
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.core.config import settings
from app.models.swinir.model import swinir_model, TASK_CONFIGS
from app.models.unet.model import unet_model
from app.models.stable_diffusion.model import sd_model
from app.schemas.image import ModelsResponse, ModelInfo, HealthResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["misc"])


@router.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint."""
    device = settings.get_device()
    cuda_available = False
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except (ImportError, OSError):
        pass
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        device=device,
        cuda_available=cuda_available,
    )


@router.get("/models", response_model=ModelsResponse)
def get_models():
    """List available AI models and their current status."""
    device = settings.get_device()
    cuda_available = False
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except (ImportError, OSError):
        pass

    models = []

    # SwinIR
    swinir_tasks = []
    for task, config in TASK_CONFIGS.items():
        swinir_tasks.append(f"{task}: {config['description']}")
    models.append(ModelInfo(
        name="SwinIR",
        task="; ".join(swinir_tasks),
        loaded=swinir_model.is_loaded,
        device=swinir_model.device if swinir_model.is_loaded else device,
        description="Swin Transformer for Image Restoration — super-resolution, denoising, and JPEG artifact removal.",
    ))

    # Real-ESRGAN (fast upscaler)
    from app.models.realesrgan.model import realesrgan_model
    models.append(ModelInfo(
        name="Real-ESRGAN (compact)",
        task="Fast 4x super-resolution for large images / Full HD / 4K output",
        loaded=realesrgan_model.is_loaded,
        device=realesrgan_model.device if realesrgan_model.is_loaded else device,
        description=(
            "SRVGGNetCompact (realesr-general-x4v3). "
            + ("Weights installed." if realesrgan_model.is_available else
               "Weights not installed — run scripts/download_weights.py --only sr.")
        ),
    ))

    # U-Net
    models.append(ModelInfo(
        name="U-Net",
        task="Foreground/background segmentation",
        loaded=unet_model.is_loaded,
        device=unet_model.device if unet_model.is_loaded else device,
        description="U²-Net (nested U-Net, pretrained, ONNX Runtime) for foreground segmentation; GrabCut fallback.",
    ))

    # Stable Diffusion
    models.append(ModelInfo(
        name="Stable Diffusion",
        task="Prompt-based background generation (inpainting)",
        loaded=sd_model.is_loaded,
        device=sd_model.device if sd_model.is_loaded else device,
        description=(
            f"Mode: {sd_model.mode or sd_model.resolve_mode()} (SD_MODE={settings.sd_mode}; full = "
            f"{settings.sd_model} inpainting, light = {settings.sd_light_model}). "
            f"{'Enabled' if settings.sd_enable else 'Disabled'}."
        ),
    ))

    return ModelsResponse(models=models, device=device, cuda_available=cuda_available)


@router.get("/results/{filename}")
def get_result(filename: str):
    """Serve a processed result file from the output directory."""
    # Sanitize filename to prevent path traversal
    safe_name = os.path.basename(filename)
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    file_path = settings.output_path / safe_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Result not found")

    return FileResponse(str(file_path))


@router.get("/uploads/{filename}")
def get_upload(filename: str):
    """Serve an uploaded original file from the upload directory."""
    safe_name = os.path.basename(filename)
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    file_path = settings.upload_path / safe_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Upload not found")

    return FileResponse(str(file_path))
