"""Application configuration loaded from environment variables."""

from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the entire backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Image Enhancement System"
    app_version: str = "1.0.0"
    debug: bool = True

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    # CORS — includes both 5173 and 5174
    allowed_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:5174,http://127.0.0.1:5174"
    )

    # Upload limits
    max_upload_size_mb: int = 20
    max_image_width: int = 8000
    max_image_height: int = 8000
    allowed_extensions: str = "jpg,jpeg,png,webp"

    # Storage paths (absolute or relative to backend root)
    upload_dir: str = "../storage/uploads"
    output_dir: str = "../storage/outputs"
    temp_dir: str = "../storage/temporary"
    model_checkpoint_dir: str = "../models/checkpoints"

    # Database
    database_url: str = "sqlite:///./image_enhancement.db"

    # Device
    device: str = "auto"

    # SwinIR
    swinir_task: str = "real_sr"
    swinir_scale: int = 4
    swinir_large_model: bool = False
    swinir_tile_size: int = 256  # larger tiles = far less overlap overhead (128 was ~3x slower)
    swinir_tile_overlap: int = 32

    # U-Net
    unet_checkpoint: str = "unet_segmentation.pth"
    unet_threshold: float = 0.5
    unet_input_size: int = 320
    # Path to u2net.onnx; empty = <MODEL_CHECKPOINT_DIR>/u2net.onnx (or legacy D:/u2net_models/)
    u2net_model_path: str = ""

    # Safety limits for processing
    # SwinIR on CPU is slow (~1 ms per input pixel on a laptop CPU).
    # Hard limit for SwinIR on CPU; bigger inputs use Real-ESRGAN / classical fallbacks.
    swinir_cpu_max_pixels: int = 150_000
    # In "auto" mode on CPU, super-resolution uses SwinIR only up to this size and the
    # ~20x faster Real-ESRGAN compact model above it.
    swinir_auto_max_pixels: int = 40_000
    # Real-ESRGAN (fast AI upscaler) input limit; 2.1 MP ≈ a 1080p photo → 4K in ~40 s on CPU
    realesrgan_max_input_pixels: int = 2_100_000
    # Refuse operations whose output would exceed this many pixels (memory guard).
    max_output_pixels: int = 100_000_000

    # Stable Diffusion
    # The original runwayml repository was removed from Hugging Face; this is its official mirror.
    sd_model: str = "stable-diffusion-v1-5/stable-diffusion-inpainting"
    # Where diffusers caches the downloaded model (~4 GB). Empty = Hugging Face default (~/.cache).
    sd_cache_dir: str = ""
    # "auto" = full SD inpainting with a GPU or >= 5 GB free RAM, otherwise the light model
    sd_mode: str = "auto"
    # Compressed SD 1.x text-to-image model (~1.8 GB) for CPU machines with limited memory
    sd_light_model: str = "nota-ai/bk-sdm-tiny"
    # Unload the diffusion model after this many idle seconds to give the RAM back (0 = never)
    sd_idle_unload_seconds: int = 300
    sd_num_inference_steps: int = 6
    sd_guidance_scale: float = 1.5
    # LCM-LoRA: 4-8 step generation (about 4-5x faster than standard 20+ steps)
    sd_use_lcm: bool = True
    # Weights precision on CPU. "float32" is the safe default: CPUs without native bf16
    # instructions (most laptops) run bfloat16 hundreds of times slower.
    sd_cpu_dtype: str = "float32"
    # Tiny autoencoder (TAESD): ~2 GB lower peak memory and much faster encode/decode.
    # The subject is pasted back from the original photo, so its quality is unaffected.
    sd_tiny_vae: bool = True
    sd_image_width: int = 512
    sd_image_height: int = 512
    sd_low_vram: bool = False
    sd_enable: bool = False

    # ---- Derived properties ----

    @property
    def allowed_origins_list(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def allowed_extensions_list(self) -> List[str]:
        return [e.strip().lower() for e in self.allowed_extensions.split(",")]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def resolve_path(self, path_str: str) -> Path:
        """Return an absolute Path. Absolute strings are used as-is;
        relative strings are resolved from the backend root directory."""
        p = Path(path_str)
        if p.is_absolute():
            p.mkdir(parents=True, exist_ok=True)
            return p
        backend_root = Path(__file__).resolve().parent.parent.parent
        resolved = (backend_root / path_str).resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    @property
    def upload_path(self) -> Path:
        return self.resolve_path(self.upload_dir)

    @property
    def output_path(self) -> Path:
        return self.resolve_path(self.output_dir)

    @property
    def temp_path(self) -> Path:
        return self.resolve_path(self.temp_dir)

    @property
    def checkpoint_path(self) -> Path:
        return self.resolve_path(self.model_checkpoint_dir)

    def get_device(self) -> str:
        if self.device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except (ImportError, OSError):
                return "cpu"
        return self.device


settings = Settings()
