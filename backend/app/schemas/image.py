"""Pydantic schemas for image upload and processing requests/responses."""

from typing import Literal, Optional, List
from pydantic import BaseModel, Field


# ----- Upload -----

class UploadResponse(BaseModel):
    filename: str
    safe_filename: str
    width: int
    height: int
    size_bytes: int
    message: str = "Upload successful"


# ----- Enhancement -----

class SuperResolutionRequest(BaseModel):
    filename: str = Field(..., description="Safe filename of the uploaded image")
    scale: int = Field(2, ge=2, le=4, description="Upscale factor (2 or 4); ignored when target_long_side is set")
    target_long_side: Optional[int] = Field(
        None, ge=256, le=7680,
        description="Resize so the longer side has this many pixels (e.g. 1920 = Full HD, 3840 = 4K UHD)",
    )
    model: Literal["auto", "swinir", "realesrgan"] = Field(
        "auto", description="auto picks SwinIR for small images and Real-ESRGAN for large ones on CPU",
    )
    tile_size: Optional[int] = Field(None, ge=64, le=512, description="Tile size for large images")


class DenoiseRequest(BaseModel):
    filename: str = Field(..., description="Safe filename of the uploaded image")
    noise_level: int = Field(15, ge=5, le=55, description="Noise level (5-55)")


class RestoreRequest(BaseModel):
    filename: str = Field(..., description="Safe filename of the uploaded image")


# ----- Segmentation -----

class SegmentationRequest(BaseModel):
    filename: str = Field(..., description="Safe filename of the uploaded image")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Mask binarization threshold")


# ----- Background editing -----

class BackgroundRemovalRequest(BaseModel):
    filename: str = Field(..., description="Safe filename of the uploaded image")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Mask binarization threshold")
    edge_refinement: bool = Field(True, description="Apply edge refinement")


class BackgroundGenerationRequest(BaseModel):
    filename: str = Field(..., description="Safe filename of the uploaded image")
    prompt: str = Field(..., min_length=1, max_length=500, description="Text prompt for background generation")
    negative_prompt: str = Field("", max_length=500, description="Negative prompt")
    num_inference_steps: int = Field(6, ge=2, le=50, description="Diffusion steps (LCM uses 4-8)")
    guidance_scale: float = Field(1.5, ge=1.0, le=20.0, description="Guidance scale (LCM uses 1-2)")
    seed: Optional[int] = Field(None, description="Random seed for reproducibility")


# ----- Pipeline -----

class PipelineRequest(BaseModel):
    filename: str = Field(..., description="Safe filename of the uploaded image")
    do_enhance: bool = Field(True, description="Apply SwinIR enhancement")
    do_segment: bool = Field(True, description="Apply U-Net segmentation")
    do_background_edit: bool = Field(False, description="Apply Stable Diffusion background replacement")
    enhance_scale: int = Field(2, ge=2, le=4)
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    bg_prompt: str = Field("", max_length=500, description="Background prompt if bg edit is enabled")
    bg_negative_prompt: str = Field("", max_length=500)
    bg_steps: int = Field(6, ge=2, le=50)
    bg_guidance_scale: float = Field(1.5, ge=1.0, le=20.0)


# ----- Generic processing response -----

class ProcessingResponse(BaseModel):
    success: bool
    operation: str
    output_filename: str
    output_url: str
    duration_seconds: float
    original_width: int
    original_height: int
    output_width: int
    output_height: int
    model_used: str
    parameters: dict
    message: str = ""


class SegmentationResponse(BaseModel):
    success: bool
    operation: str
    mask_filename: str
    mask_url: str
    transparent_filename: str
    transparent_url: str
    duration_seconds: float
    model_used: str
    dice: Optional[float] = None
    iou: Optional[float] = None
    message: str = ""


class BackgroundEditResponse(BaseModel):
    success: bool
    operation: str
    output_filename: str
    output_url: str
    duration_seconds: float
    model_used: str
    prompt: str
    message: str = ""


# ----- History -----

class HistoryItem(BaseModel):
    id: int
    original_filename: str
    safe_filename: str
    upload_timestamp: Optional[str] = None
    operation: str
    model_used: Optional[str] = None
    parameters: Optional[dict] = None
    duration_seconds: Optional[float] = None
    output_filename: Optional[str] = None
    output_path: Optional[str] = None
    status: str
    error_message: Optional[str] = None
    original_width: Optional[int] = None
    original_height: Optional[int] = None
    output_width: Optional[int] = None
    output_height: Optional[int] = None


class HistoryListResponse(BaseModel):
    items: List[HistoryItem]
    total: int


# ----- Model info -----

class ModelInfo(BaseModel):
    name: str
    task: str
    loaded: bool
    device: str
    description: str


class ModelsResponse(BaseModel):
    models: List[ModelInfo]
    device: str
    cuda_available: bool


# ----- Health -----

class HealthResponse(BaseModel):
    status: str
    version: str
    device: str
    cuda_available: bool


# ----- Async job (for Stable Diffusion) -----

class JobResponse(BaseModel):
    job_id: str
    status: str
    message: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str  # pending, running, completed, failed
    progress: float
    stage: Optional[str] = None
    elapsed_seconds: Optional[float] = None
    result: Optional[dict] = None
    error: Optional[str] = None
