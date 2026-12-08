"""Segmentation service — orchestrates U-Net inference, mask generation, and background removal."""

import logging
import time
import uuid

import numpy as np
from PIL import Image

from app.core.config import settings
from app.core.security import is_safe_path
from app.utils.image_utils import load_image
from app.models.unet.model import unet_model

logger = logging.getLogger(__name__)


class SegmentationService:
    """Handles segmentation and background removal operations via U-Net."""

    def __init__(self):
        self.output_dir = settings.output_path

    def _resolve_uploaded(self, filename: str):
        upload_path = settings.upload_path / filename
        if not is_safe_path(settings.upload_path, upload_path):
            raise ValueError("Invalid file path")
        if not upload_path.exists():
            raise FileNotFoundError(f"File not found: {filename}")
        return upload_path

    def segment(self, filename: str, threshold: float = 0.5) -> dict:
        """Run U-Net segmentation and produce mask + transparent image."""
        start = time.time()

        upload_path = self._resolve_uploaded(filename)
        image = load_image(upload_path)
        orig_w, orig_h = image.size

        mask_array, transparent_image, meta = unet_model.segment(image, threshold=threshold)

        # Save mask
        mask_filename = f"mask_{uuid.uuid4().hex[:16]}.png"
        mask_path = self.output_dir / mask_filename
        mask_image = Image.fromarray(mask_array, mode="L")
        mask_image.save(mask_path, format="PNG")

        # Save transparent image
        transparent_filename = f"transparent_{uuid.uuid4().hex[:16]}.png"
        transparent_path = self.output_dir / transparent_filename
        transparent_image.save(transparent_path, format="PNG")

        duration = time.time() - start

        return {
            "success": True,
            "operation": "segmentation",
            "mask_filename": mask_filename,
            "mask_url": f"/api/v1/results/{mask_filename}",
            "transparent_filename": transparent_filename,
            "transparent_url": f"/api/v1/results/{transparent_filename}",
            "duration_seconds": round(duration, 3),
            "model_used": meta.get("model", "GrabCut"),
            "dice": None,
            "iou": None,
            "message": "Segmentation completed successfully.",
        }

    def remove_background(self, filename: str, threshold: float = 0.5, edge_refinement: bool = True) -> dict:
        """Remove background: segment + produce transparent PNG with optional edge refinement."""
        start = time.time()

        upload_path = self._resolve_uploaded(filename)
        image = load_image(upload_path)
        orig_w, orig_h = image.size

        mask_array, transparent_image, meta = unet_model.segment(image, threshold=threshold)

        # Optional edge refinement: additional feathering on top of what GrabCut already does
        if edge_refinement:
            try:
                import cv2
                alpha = np.array(transparent_image.split()[-1])
                # Smooth only the transition zone (pixels between 10 and 245)
                blurred = cv2.GaussianBlur(alpha, (5, 5), 1.5)
                # Keep hard whites/blacks, only blend the edge zone
                alpha = np.where(alpha > 245, 255,
                        np.where(alpha < 10, 0, blurred)).astype(np.uint8)
                transparent_image.putalpha(Image.fromarray(alpha, mode="L"))
            except ImportError:
                pass

        transparent_filename = f"bg_removed_{uuid.uuid4().hex[:16]}.png"
        transparent_path = self.output_dir / transparent_filename
        transparent_image.save(transparent_path, format="PNG")

        # Also save the mask for reference
        mask_filename = f"mask_{uuid.uuid4().hex[:16]}.png"
        mask_path = self.output_dir / mask_filename
        Image.fromarray(mask_array, mode="L").save(mask_path, format="PNG")

        duration = time.time() - start

        return {
            "success": True,
            "operation": "background_removal",
            "mask_filename": mask_filename,
            "mask_url": f"/api/v1/results/{mask_filename}",
            "transparent_filename": transparent_filename,
            "transparent_url": f"/api/v1/results/{transparent_filename}",
            "duration_seconds": round(duration, 3),
            "model_used": meta.get("model", "GrabCut"),
            "dice": None,
            "iou": None,
            "message": "Background removal completed successfully.",
        }


segmentation_service = SegmentationService()
