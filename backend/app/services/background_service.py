"""Background editing service — prompt-based background replacement.

Steps:
  1. Segment the subject with U2Net (soft alpha matte at full resolution).
  2. Resize to an SD working size that keeps the aspect ratio (long side = SD_IMAGE_WIDTH,
     multiples of 8) and build an inpainting mask: background (+ a small margin around
     the subject) = repaint, subject = keep.
  3. Stable Diffusion inpainting generates the new background from the prompt.
  4. The generated background is upscaled to the original size and the ORIGINAL subject
     is composited on top with its alpha matte, so the subject stays sharp at full
     resolution instead of being degraded by the 512 px diffusion pass.
"""

import logging
import threading
import time
import uuid
from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from app.core.config import settings
from app.core.security import is_safe_path
from app.utils.image_utils import load_image
from app.models.unet.model import unet_model
from app.models.stable_diffusion.model import sd_model

logger = logging.getLogger(__name__)

# (fraction 0-1, human readable stage)
StageCallback = Callable[[float, str], None]

# Only one diffusion run at a time: two concurrent runs would exhaust RAM on CPU machines.
generation_lock = threading.Lock()


def _working_size(w: int, h: int, long_side: int) -> Tuple[int, int]:
    scale = long_side / max(w, h)
    ww = max(256, int(round(w * scale / 8)) * 8)
    hh = max(256, int(round(h * scale / 8)) * 8)
    return ww, hh


class BackgroundService:
    """Handles prompt-based background generation via Stable Diffusion inpainting."""

    def __init__(self):
        self.output_dir = settings.output_path

    def _resolve_uploaded(self, filename: str):
        upload_path = settings.upload_path / filename
        if not is_safe_path(settings.upload_path, upload_path):
            raise ValueError("Invalid file path")
        if not upload_path.exists():
            raise FileNotFoundError(f"File not found: {filename}")
        return upload_path

    def replace_background(
        self,
        image: Image.Image,
        prompt: str,
        negative_prompt: str = "",
        num_inference_steps: int = 6,
        guidance_scale: float = 1.5,
        seed: Optional[int] = None,
        threshold: float = None,
        on_stage: Optional[StageCallback] = None,
    ) -> Tuple[Image.Image, dict]:
        """Replace the background of *image*. Returns (RGB image at original size, metadata)."""

        def stage(frac: float, text: str):
            logger.info(f"[bg-replace] {text}")
            if on_stage:
                on_stage(frac, text)

        image = image.convert("RGB")
        orig_w, orig_h = image.size

        if not sd_model.is_loaded:
            mode = sd_model.resolve_mode()
            size = "~1.8 GB" if mode == "light" else "~4 GB"
            stage(0.02, f"Loading Stable Diffusion ({mode} mode)" + (
                "" if sd_model.is_cached(mode) else f" — first run: downloading {size}, this can take a while"
            ) + "...")
            sd_model.load()

        # 1) Subject matte at full resolution
        stage(0.08, "Detecting the subject (U2Net)...")
        mask_bin, transparent, seg_meta = unet_model.segment(
            image, threshold=threshold if threshold is not None else settings.unet_threshold
        )
        alpha = np.asarray(transparent.getchannel("A"), dtype=np.float32) / 255.0

        # 2) Working size + inpainting mask (white = repaint background)
        ww, wh = _working_size(orig_w, orig_h, settings.sd_image_width)
        work_img = image.resize((ww, wh), Image.LANCZOS)
        fg_small = Image.fromarray(mask_bin, mode="L").resize((ww, wh), Image.BILINEAR)
        # shrink the kept region slightly so SD also repaints the old background halo
        fg_small = fg_small.point(lambda v: 255 if v > 127 else 0).filter(ImageFilter.MinFilter(5))
        inpaint_mask = Image.eval(fg_small, lambda v: 255 - v)

        # 3) Diffusion
        steps, _ = sd_model.effective_settings(num_inference_steps, guidance_scale)

        def on_step(i: int, n: int):
            stage(0.12 + 0.8 * i / n, f"Generating background: step {i}/{n}")

        stage(0.12, f"Generating background: step 0/{steps}")
        generated, sd_meta = sd_model.generate(
            work_img, inpaint_mask, prompt, negative_prompt,
            num_inference_steps, guidance_scale, seed, progress=on_step,
        )

        # 4) Composite the original subject over the upscaled background
        stage(0.95, "Compositing the subject onto the new background...")
        background = np.asarray(generated.resize((orig_w, orig_h), Image.LANCZOS), dtype=np.float32)
        original = np.asarray(image, dtype=np.float32)
        a = alpha[..., None]
        out = (original * a + background * (1.0 - a)).round().clip(0, 255).astype(np.uint8)

        meta = {**sd_meta, "segmentation_model": seg_meta.get("model")}
        return Image.fromarray(out, mode="RGB"), meta

    def generate_background(
        self,
        filename: str,
        prompt: str,
        negative_prompt: str = "",
        num_inference_steps: int = 6,
        guidance_scale: float = 1.5,
        seed: int = None,
        on_stage: Optional[StageCallback] = None,
    ) -> dict:
        """Load an uploaded image, replace its background and save the result."""
        start = time.time()
        image = load_image(self._resolve_uploaded(filename))

        output_image, meta = self.replace_background(
            image, prompt, negative_prompt, num_inference_steps, guidance_scale, seed,
            on_stage=on_stage,
        )

        out_filename = f"bg_gen_{uuid.uuid4().hex[:16]}.png"
        output_image.save(self.output_dir / out_filename, format="PNG")

        return {
            "success": True,
            "operation": "background_generation",
            "output_filename": out_filename,
            "output_url": f"/api/v1/results/{out_filename}",
            "duration_seconds": round(time.time() - start, 3),
            "model_used": f"Stable Diffusion ({meta.get('model', 'unknown')}) + {meta.get('segmentation_model')}",
            "prompt": prompt,
            "steps": meta.get("steps"),
            "guidance_scale": meta.get("guidance_scale"),
            "message": (
                f"Background generated in {meta.get('steps')} steps at {meta.get('working_size')} "
                f"and composited with the original subject at {image.width}x{image.height}."
            ),
        }


background_service = BackgroundService()
