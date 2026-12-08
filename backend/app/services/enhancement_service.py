"""Image enhancement service — orchestrates SwinIR / Real-ESRGAN inference and result storage.

Super-resolution engines, in order of preference:
  * SwinIR (best quality, ~1 ms per input pixel on a laptop CPU)
  * Real-ESRGAN compact (AI, ~20x faster: used for larger images on CPU)
  * Lanczos (classical fallback when no weights are installed)
Denoising / restoration fall back to OpenCV non-local means / unsharp masking.
"""

import logging
import time
import uuid
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from app.core.config import settings
from app.core.security import is_safe_path
from app.utils.image_utils import load_image
from app.models.swinir.model import swinir_model, SwinIRUnavailableError
from app.models.realesrgan.model import realesrgan_model

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Classical-processing fallbacks (no ML weights required)
# ---------------------------------------------------------------------------

def _classical_super_resolution(image: Image.Image, scale: int) -> Image.Image:
    """High-quality Lanczos upscaling as a fallback for SwinIR SR."""
    new_w = image.width * scale
    new_h = image.height * scale
    return image.resize((new_w, new_h), Image.LANCZOS)


def _classical_denoise(image: Image.Image, noise_level: int) -> Image.Image:
    """OpenCV non-local means denoising fallback (edge-preserving, fast)."""
    try:
        import cv2
        img_np = np.array(image.convert("RGB"))
        # Filter strength scales with the expected noise standard deviation (5-55)
        h = max(3.0, 0.65 * noise_level)
        denoised = cv2.fastNlMeansDenoisingColored(img_np, None, h, h, 7, 21)
        return Image.fromarray(denoised, mode="RGB")
    except ImportError:
        # Pure-PIL Gaussian box blur fallback
        from PIL import ImageFilter
        radius = max(0.5, noise_level / 20.0)
        return image.convert("RGB").filter(ImageFilter.GaussianBlur(radius=radius))


def _classical_restore(image: Image.Image) -> Image.Image:
    """Unsharp-mask sharpening as a fallback for JPEG artifact removal."""
    from PIL import ImageFilter, ImageEnhance
    img_rgb = image.convert("RGB")
    # Unsharp mask to remove blockiness and re-sharpen
    restored = img_rgb.filter(ImageFilter.UnsharpMask(radius=1, percent=120, threshold=3))
    # Slight contrast boost
    restored = ImageEnhance.Contrast(restored).enhance(1.05)
    return restored


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class EnhancementService:
    """Handles image enhancement operations via SwinIR (with classical fallback)."""

    def __init__(self):
        self.output_dir = settings.output_path

    def _resolve_uploaded(self, filename: str) -> Path:
        """Resolve the uploaded file path with safety checks."""
        upload_path = settings.upload_path / filename
        if not is_safe_path(settings.upload_path, upload_path):
            raise ValueError("Invalid file path")
        if not upload_path.exists():
            raise FileNotFoundError(f"File not found: {filename}")
        return upload_path

    @staticmethod
    def _check_output_size(width: int, height: int) -> None:
        if width * height > settings.max_output_pixels:
            raise ValueError(
                f"Output would be {width}x{height} pixels, which exceeds the limit of "
                f"{settings.max_output_pixels:,} pixels. Use a smaller image or scale factor."
            )

    def upscale_image(
        self,
        image: Image.Image,
        scale: int = 4,
        target_long_side: Optional[int] = None,
        model: str = "auto",
        tile_size: Optional[int] = None,
    ) -> Tuple[Image.Image, str, str, dict]:
        """Upscale an image with the best available engine.

        Returns (output_image, model_used, message, parameters).
        """
        w, h = image.size
        if target_long_side:
            factor = target_long_side / max(w, h)
            if factor <= 1.0:
                raise ValueError(
                    f"The image ({w}x{h}) is already at least {target_long_side}px on its longer side. "
                    "Choose a 2x or 4x scale instead."
                )
        else:
            factor = float(scale)
        out_w, out_h = max(1, round(w * factor)), max(1, round(h * factor))
        self._check_output_size(out_w, out_h)

        alpha = image.getchannel("A") if image.mode in ("RGBA", "LA") else None
        rgb = image.convert("RGB")
        on_cpu = settings.get_device() == "cpu"
        pixels = w * h
        notes = []
        result = None
        model_used = ""

        # 1) SwinIR — best quality; on CPU only for small images unless explicitly chosen
        use_swinir = model == "swinir" or (
            model == "auto" and (not on_cpu or pixels <= settings.swinir_auto_max_pixels)
        )
        if use_swinir:
            sr_task = "real_sr" if settings.swinir_task == "real_sr" else "classical_sr"
            try:
                result, meta = swinir_model.enhance(
                    image=rgb, task=sr_task, scale=2 if factor <= 2 else 4, tile_size=tile_size
                )
                model_used = f"SwinIR ({meta.get('checkpoint', 'unknown')})"
            except SwinIRUnavailableError as e:
                logger.warning(f"SwinIR unavailable: {e}")
                notes.append(f"SwinIR not used: {e}")

        # 2) Real-ESRGAN compact — fast AI upscaler, multiple 4x passes for big factors
        if result is None and model in ("auto", "realesrgan", "swinir"):
            if not realesrgan_model.is_available:
                notes.append("Real-ESRGAN weights not installed (run scripts/download_weights.py --only sr).")
            elif pixels > settings.realesrgan_max_input_pixels:
                notes.append(
                    f"Image too large for AI upscaling on this device "
                    f"(> {settings.realesrgan_max_input_pixels:,} pixels)."
                )
            else:
                cur, achieved = rgb, 1
                while achieved < factor:
                    if achieved > 1 and cur.width * cur.height > settings.realesrgan_max_input_pixels // 2:
                        break  # a further pass would be too slow; finish with Lanczos
                    cur, _ = realesrgan_model.upscale(cur)
                    achieved *= 4
                result = cur
                model_used = "Real-ESRGAN (realesr-general-x4v3)" + (" x2 passes" if achieved > 4 else "")

        # 3) Classical fallback
        if result is None:
            result = rgb.resize((out_w, out_h), Image.LANCZOS)
            model_used = "Lanczos (fallback)"

        if result.size != (out_w, out_h):
            # AI output → exact requested size (downsampling AI output also adds crispness)
            result = result.resize((out_w, out_h), Image.LANCZOS)
        if alpha is not None:
            result = result.convert("RGBA")
            result.putalpha(alpha.resize((out_w, out_h), Image.LANCZOS))

        label = f"{target_long_side}px long side" if target_long_side else f"×{scale}"
        message = f"Upscaled {w}x{h} → {out_w}x{out_h} ({label}) using {model_used}."
        if notes:
            message += " " + " ".join(notes)
        params = {
            "scale": round(factor, 3),
            "target_long_side": target_long_side,
            "model": model,
            "tile_size": tile_size or settings.swinir_tile_size,
        }
        return result, model_used, message, params

    def super_resolution(
        self,
        filename: str,
        scale: int = 4,
        tile_size: Optional[int] = None,
        target_long_side: Optional[int] = None,
        model: str = "auto",
    ) -> dict:
        """Run AI super-resolution on the uploaded image."""
        start = time.time()

        upload_path = self._resolve_uploaded(filename)
        image = load_image(upload_path)
        orig_w, orig_h = image.size

        output_image, model_used, message, params = self.upscale_image(
            image, scale=scale, target_long_side=target_long_side, model=model, tile_size=tile_size
        )

        out_filename = f"sr_{uuid.uuid4().hex[:16]}.png"
        output_image.save(self.output_dir / out_filename, format="PNG")

        return {
            "success": True,
            "operation": "super_resolution",
            "output_filename": out_filename,
            "output_url": f"/api/v1/results/{out_filename}",
            "duration_seconds": round(time.time() - start, 3),
            "original_width": orig_w,
            "original_height": orig_h,
            "output_width": output_image.width,
            "output_height": output_image.height,
            "model_used": model_used,
            "parameters": params,
            "message": message,
        }

    def denoise(self, filename: str, noise_level: int = 15) -> dict:
        """Run SwinIR denoising (or bilateral filter fallback) on the uploaded image."""
        start = time.time()

        upload_path = self._resolve_uploaded(filename)
        image = load_image(upload_path)
        orig_w, orig_h = image.size

        model_used = "SwinIR"
        message = "Denoising completed successfully."

        try:
            output_image, meta = swinir_model.enhance(
                image=image,
                task="denoise",
                scale=1,
                noise_level=noise_level,
            )
            model_used = f"SwinIR ({meta.get('checkpoint', 'unknown')})"
        except SwinIRUnavailableError as e:
            logger.warning(f"SwinIR unavailable — using bilateral filter fallback. ({e})")
            output_image = _classical_denoise(image, noise_level)
            model_used = f"Non-local means (fallback, noise_level={noise_level})"
            message = f"Denoising completed using OpenCV non-local means. SwinIR not used: {e}"

        out_filename = f"dn_{uuid.uuid4().hex[:16]}.png"
        out_path = self.output_dir / out_filename
        output_image.save(out_path, format="PNG")

        duration = time.time() - start

        return {
            "success": True,
            "operation": "denoise",
            "output_filename": out_filename,
            "output_url": f"/api/v1/results/{out_filename}",
            "duration_seconds": round(duration, 3),
            "original_width": orig_w,
            "original_height": orig_h,
            "output_width": output_image.width,
            "output_height": output_image.height,
            "model_used": model_used,
            "parameters": {"noise_level": noise_level, "task": "denoise"},
            "message": message,
        }

    def restore(self, filename: str) -> dict:
        """Run SwinIR image restoration (or unsharp-mask fallback) on the uploaded image."""
        start = time.time()

        upload_path = self._resolve_uploaded(filename)
        image = load_image(upload_path)
        orig_w, orig_h = image.size

        model_used = "SwinIR"
        message = "Image restoration completed successfully."

        try:
            output_image, meta = swinir_model.enhance(
                image=image,
                task="jpeg",
                scale=1,
            )
            model_used = f"SwinIR ({meta.get('checkpoint', 'unknown')})"
        except SwinIRUnavailableError as e:
            logger.warning(f"SwinIR unavailable — using unsharp-mask fallback. ({e})")
            output_image = _classical_restore(image)
            model_used = "Unsharp Mask + Contrast (fallback)"
            message = f"Restoration completed using unsharp-mask sharpening. SwinIR not used: {e}"

        out_filename = f"rs_{uuid.uuid4().hex[:16]}.png"
        out_path = self.output_dir / out_filename
        output_image.save(out_path, format="PNG")

        duration = time.time() - start

        return {
            "success": True,
            "operation": "restore",
            "output_filename": out_filename,
            "output_url": f"/api/v1/results/{out_filename}",
            "duration_seconds": round(duration, 3),
            "original_width": orig_w,
            "original_height": orig_h,
            "output_width": output_image.width,
            "output_height": output_image.height,
            "model_used": model_used,
            "parameters": {"task": "jpeg"},
            "message": message,
        }


enhancement_service = EnhancementService()
