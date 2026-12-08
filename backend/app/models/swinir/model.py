"""SwinIR model wrapper — lazy-loads torch only when first used.

If PyTorch is unavailable (e.g. blocked by OS Application Control policy),
all calls raise FileNotFoundError so the enhancement service can fall back
to its classical-processing path without crashing the application.
"""

import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from app.core.config import settings

logger = logging.getLogger(__name__)

# Try importing torch once at module level but don't fail if blocked.
try:
    import torch
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except (ImportError, OSError):
    _TORCH_AVAILABLE = False
    logger.warning("PyTorch is not available — SwinIR will be disabled. Classical fallbacks will be used.")


class SwinIRUnavailableError(FileNotFoundError):
    """Raised when SwinIR cannot run (no torch, no checkpoint, or an incompatible
    checkpoint). Subclasses FileNotFoundError so services fall back to classical
    processing instead of failing the request."""


# Hyper-parameters of the official SwinIR-M checkpoints
# (see main_test_swinir.py in https://github.com/JingyunLiang/SwinIR).
_COMMON = {
    "in_chans": 3,
    "embed_dim": 180,
    "depths": [6, 6, 6, 6, 6, 6],
    "num_heads": [6, 6, 6, 6, 6, 6],
    "mlp_ratio": 2,
}

TASK_CONFIGS = {
    "classical_sr": {
        **_COMMON,
        "description": "Classical super-resolution (DIV2K-trained)",
        "upsampler": "pixelshuffle",
        "img_size": 48,
        "window_size": 8,
        "img_range": 1.0,
        "needs_upscale": True,
    },
    "real_sr": {
        **_COMMON,
        "description": "Real-world super-resolution (BSRGAN-trained)",
        "upsampler": "nearest+conv",
        "img_size": 64,
        "window_size": 8,
        "img_range": 1.0,
        "needs_upscale": True,
    },
    "denoise": {
        **_COMMON,
        "description": "Colour Gaussian denoising",
        "upsampler": "",
        "img_size": 128,
        "window_size": 8,
        "img_range": 1.0,
        "needs_upscale": False,
    },
    "jpeg": {
        **_COMMON,
        "description": "Colour JPEG compression artifact removal",
        "upsampler": "",
        "img_size": 126,
        "window_size": 7,
        "img_range": 255.0,
        "needs_upscale": False,
    },
}

# Official release file names (https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0)
CHECKPOINT_MAP = {
    "classical_sr_x2": "001_classicalSR_DIV2K_s48w8_SwinIR-M_x2.pth",
    "classical_sr_x4": "001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth",
    "real_sr_x2": "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x2_GAN.pth",
    "real_sr_x4": "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth",
    "denoise_15": "005_colorDN_DFWB_s128w8_SwinIR-M_noise15.pth",
    "denoise_25": "005_colorDN_DFWB_s128w8_SwinIR-M_noise25.pth",
    "denoise_50": "005_colorDN_DFWB_s128w8_SwinIR-M_noise50.pth",
    "jpeg": "006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg10.pth",
}

DENOISE_LEVELS = (15, 25, 50)


def custom_checkpoint_name(task: str, variant: int) -> str:
    """File name for a checkpoint trained with scripts/train_swinir.py that the loader's
    fallback scan (_scan_for) will pick up."""
    if task == "classical_sr":
        return f"custom_classicalSR_SwinIR-M_x{variant}.pth"
    if task == "real_sr":
        return f"custom_realSR_SwinIR-M_x{variant}.pth"
    if task == "denoise":
        return f"custom_colorDN_SwinIR-M_noise{variant}.pth"
    return "custom_colorCAR_SwinIR-M.pth"


class SwinIRModel:
    """Lazy-loading SwinIR model wrapper. No-ops gracefully when torch is unavailable."""

    def __init__(self):
        self._model = None
        self._device: str = "cpu"
        self._loaded_task: Optional[str] = None
        self._loaded_variant: Optional[int] = None
        self._checkpoint_path: Optional[str] = None

    @property
    def device(self) -> str:
        return self._device

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def loaded_task(self) -> Optional[str]:
        return self._loaded_task

    @staticmethod
    def _key(task: str, variant: int) -> str:
        if task in ("classical_sr", "real_sr"):
            return f"{task}_x{variant}"
        if task == "denoise":
            return f"denoise_{variant}"
        return task

    def _scan_for(self, task: str, variant: int) -> Optional[str]:
        """Look for a compatible (SwinIR-M, colour) checkpoint with a non-standard name."""
        ckpt_dir = settings.checkpoint_path
        if not ckpt_dir.exists():
            return None
        for f in ckpt_dir.iterdir():
            n = f.name.lower()
            if not n.endswith(".pth") or "swinir-m" not in n:
                continue
            if task == "classical_sr" and "classicalsr" in n and f"_x{variant}" in n:
                return str(f)
            if task == "real_sr" and "realsr" in n and f"_x{variant}" in n:
                return str(f)
            if task == "denoise" and "colordn" in n and f"noise{variant}" in n:
                return str(f)
            if task == "jpeg" and "colorcar" in n:
                return str(f)
        return None

    def _find_checkpoint(self, task: str, variant: int) -> Optional[str]:
        expected_name = CHECKPOINT_MAP.get(self._key(task, variant))
        if expected_name:
            path = settings.checkpoint_path / expected_name
            if path.exists():
                return str(path)
        return self._scan_for(task, variant)

    def _resolve_variant(self, task: str, scale: int, noise_level: int) -> int:
        """SR -> scale factor; denoise -> nearest trained noise level (preferring
        levels whose checkpoint is present); jpeg -> 1."""
        if task in ("classical_sr", "real_sr"):
            return scale
        if task == "denoise":
            available = [lv for lv in DENOISE_LEVELS if self._find_checkpoint("denoise", lv)]
            candidates = available or list(DENOISE_LEVELS)
            return min(candidates, key=lambda lv: abs(lv - noise_level))
        return 1

    def load(self, task: str, variant: int = 4) -> None:
        if not _TORCH_AVAILABLE:
            raise SwinIRUnavailableError(
                "PyTorch is not available on this system. SwinIR requires PyTorch."
            )
        if self._model is not None and self._loaded_task == task and self._loaded_variant == variant:
            return

        config = TASK_CONFIGS.get(task)
        if config is None:
            raise ValueError(f"Unsupported task '{task}'")

        ckpt_path = self._find_checkpoint(task, variant)
        if ckpt_path is None:
            raise SwinIRUnavailableError(
                f"No SwinIR checkpoint found for task='{task}' ({self._key(task, variant)}). "
                f"Expected {CHECKPOINT_MAP.get(self._key(task, variant), 'a SwinIR-M checkpoint')} "
                f"in {settings.checkpoint_path}. Run scripts/download_weights.py to download it."
            )

        from app.models.swinir.architecture import SwinIR

        upscale = variant if config["needs_upscale"] else 1
        try:
            model = SwinIR(
                upscale=upscale,
                in_chans=config["in_chans"],
                img_size=config["img_size"],
                window_size=config["window_size"],
                img_range=config["img_range"],
                depths=config["depths"],
                embed_dim=config["embed_dim"],
                num_heads=config["num_heads"],
                mlp_ratio=config["mlp_ratio"],
                upsampler=config["upsampler"],
                resi_connection="1conv",
                task=task,
            )

            logger.info(f"Loading SwinIR checkpoint from {ckpt_path}")
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            for k in ("params_ema", "params", "state_dict"):
                if isinstance(checkpoint, dict) and k in checkpoint:
                    checkpoint = checkpoint[k]
                    break
            # attn_mask buffers are recomputed for the actual input size at runtime
            state_dict = {
                k.replace("module.", ""): v
                for k, v in checkpoint.items()
                if not k.endswith("attn_mask")
            }
            model.load_state_dict(state_dict, strict=True)
        except (RuntimeError, KeyError, ValueError, OSError) as e:
            raise SwinIRUnavailableError(
                f"Checkpoint {os.path.basename(ckpt_path)} is incompatible with the SwinIR-M "
                f"'{task}' configuration: {e}"
            ) from e

        self._device = settings.get_device()
        model.eval()
        model = model.to(self._device)

        if self._model is not None:
            del self._model
            if self._device == "cuda":
                torch.cuda.empty_cache()

        self._model = model
        self._loaded_task = task
        self._loaded_variant = variant
        self._checkpoint_path = ckpt_path
        logger.info(f"SwinIR loaded: task={task}, variant={variant}, device={self._device}")

    def _pad_to_multiple(self, img_tensor, multiple: int = 8):
        _, _, h, w = img_tensor.shape
        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple
        if pad_h == 0 and pad_w == 0:
            return img_tensor, (0, 0, 0, 0)
        # reflect padding needs pad < dim; replicate works for tiny images too
        mode = "reflect" if (pad_h < h and pad_w < w) else "replicate"
        padded = F.pad(img_tensor, (0, pad_w, 0, pad_h), mode=mode)
        return padded, (0, 0, pad_w, pad_h)

    def _gaussian_weight(self, size: int):
        sigma = size / 6.0
        coords = torch.arange(size, dtype=torch.float32) - size / 2.0 + 0.5
        g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g2d = g1d.unsqueeze(0) * g1d.unsqueeze(1)
        return g2d / g2d.max()

    def enhance(
        self,
        image: Image.Image,
        task: str = "real_sr",
        scale: int = 4,
        tile_size: Optional[int] = None,
        noise_level: int = 15,
    ) -> Tuple[Image.Image, dict]:
        if (
            settings.get_device() == "cpu"
            and settings.swinir_cpu_max_pixels > 0
            and image.width * image.height > settings.swinir_cpu_max_pixels
        ):
            raise SwinIRUnavailableError(
                f"Image is {image.width}x{image.height}; SwinIR on CPU is limited to "
                f"{settings.swinir_cpu_max_pixels:,} pixels (SWINIR_CPU_MAX_PIXELS) to keep "
                f"processing time reasonable."
            )
        variant = self._resolve_variant(task, scale, noise_level)
        self.load(task, variant)  # raises SwinIRUnavailableError if torch/checkpoint unavailable
        window_size = TASK_CONFIGS[task]["window_size"]

        if image.mode != "RGB":
            image = image.convert("RGB")

        img_np = np.array(image, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(self._device)

        metadata = {
            "task": task,
            "scale": scale if task in ("classical_sr", "real_sr") else 1,
            "checkpoint": os.path.basename(self._checkpoint_path) if self._checkpoint_path else "unknown",
            "device": self._device,
        }
        if task == "denoise":
            metadata["noise_level"] = noise_level
            metadata["model_noise_level"] = variant

        img_tensor, _ = self._pad_to_multiple(img_tensor, window_size)
        # Tiles must be a multiple of the attention window size
        ts = tile_size or settings.swinir_tile_size
        ts = max(window_size, (ts // window_size) * window_size)
        overlap = min(settings.swinir_tile_overlap, ts // 2)
        metadata["tile_size"] = ts

        _, _, h, w = img_tensor.shape
        with torch.no_grad():
            if h <= ts and w <= ts:
                output = self._model(img_tensor)
            else:
                output = self._infer_tiled(img_tensor, ts, overlap)

        # Crop away the padding (scaled for SR)
        out_scale = scale if TASK_CONFIGS[task]["needs_upscale"] else 1
        output = output[:, :, : image.height * out_scale, : image.width * out_scale]

        output = output.squeeze(0).cpu().clamp(0, 1)
        output_np = (output.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        output_image = Image.fromarray(output_np, mode="RGB")

        metadata["input_size"] = f"{image.width}x{image.height}"
        metadata["output_size"] = f"{output_image.width}x{output_image.height}"
        return output_image, metadata

    def _infer_tiled(self, img_tensor, tile_size: int, overlap: int):
        _, C, H, W = img_tensor.shape
        stride = tile_size - overlap
        is_sr = self._loaded_task in ("classical_sr", "real_sr") and self._loaded_variant > 1
        s = self._loaded_variant if is_sr else 1
        OH, OW = H * s, W * s
        output = torch.zeros((1, C, OH, OW), device=img_tensor.device)
        weight = torch.zeros((1, 1, OH, OW), device=img_tensor.device)
        gauss = self._gaussian_weight(tile_size).to(img_tensor.device)

        for y in range(0, H, stride):
            for x in range(0, W, stride):
                y2 = min(y + tile_size, H)
                x2 = min(x + tile_size, W)
                y1 = max(y2 - tile_size, 0)
                x1 = max(x2 - tile_size, 0)
                tile = img_tensor[:, :, y1:y2, x1:x2]
                th, tw = tile.shape[2], tile.shape[3]
                w_tile = gauss[:th, :tw].unsqueeze(0).unsqueeze(0)
                tile_out = self._model(tile)
                if is_sr:
                    oy1, ox1 = y1 * s, x1 * s
                    oy2, ox2 = min(y2 * s, OH), min(x2 * s, OW)
                    ah, aw = oy2 - oy1, ox2 - ox1
                    tile_out = tile_out[:, :, :ah, :aw]
                    wt = F.interpolate(w_tile, size=(ah, aw), mode="bilinear", align_corners=False)
                    output[:, :, oy1:oy2, ox1:ox2] += tile_out * wt
                    weight[:, :, oy1:oy2, ox1:ox2] += wt
                else:
                    output[:, :, y1:y2, x1:x2] += tile_out * w_tile
                    weight[:, :, y1:y2, x1:x2] += w_tile

        return output / torch.clamp(weight, min=1e-8)

    def unload(self):
        if self._model is not None:
            del self._model
            self._model = None
            self._loaded_task = None
            self._loaded_variant = None
            if _TORCH_AVAILABLE and self._device == "cuda":
                torch.cuda.empty_cache()


swinir_model = SwinIRModel()
