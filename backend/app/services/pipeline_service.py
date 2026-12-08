"""Unified pipeline service — chains enhancement, segmentation, and background editing."""

import logging
import time
import uuid

from PIL import Image

from app.core.config import settings
from app.core.security import is_safe_path
from app.utils.image_utils import load_image
from app.models.unet.model import unet_model

logger = logging.getLogger(__name__)


class PipelineService:
    """Orchestrates the complete image processing pipeline."""

    def __init__(self):
        self.output_dir = settings.output_path

    def _resolve_uploaded(self, filename: str):
        upload_path = settings.upload_path / filename
        if not is_safe_path(settings.upload_path, upload_path):
            raise ValueError("Invalid file path")
        if not upload_path.exists():
            raise FileNotFoundError(f"File not found: {filename}")
        return upload_path

    def process(
        self,
        filename: str,
        do_enhance: bool = True,
        do_segment: bool = True,
        do_background_edit: bool = False,
        enhance_scale: int = 2,
        threshold: float = 0.5,
        bg_prompt: str = "",
        bg_negative_prompt: str = "",
        bg_steps: int = 20,
        bg_guidance_scale: float = 7.5,
    ) -> dict:
        """Run the complete pipeline.

        Each step feeds into the next:
          1. (Optional) SwinIR enhancement → enhanced image
          2. (Optional) U-Net segmentation → mask + transparent image
          3. (Optional) Stable Diffusion background replacement → final image

        Returns a dict with all intermediate and final results.
        """
        start = time.time()

        upload_path = self._resolve_uploaded(filename)
        image = load_image(upload_path)
        if image.mode != "RGB":
            image = image.convert("RGB")
        orig_w, orig_h = image.size

        results = {
            "success": True,
            "operation": "pipeline",
            "steps_completed": [],
            "original_width": orig_w,
            "original_height": orig_h,
        }

        current_image = image.copy()
        final_candidate = None  # image to output when no background edit is requested
        models_used = []

        # Step 1: Enhancement
        if do_enhance:
            out_px = orig_w * enhance_scale * orig_h * enhance_scale
            if out_px > settings.max_output_pixels:
                raise ValueError(
                    f"Enhanced image would be {orig_w * enhance_scale}x{orig_h * enhance_scale} pixels, "
                    f"exceeding the limit of {settings.max_output_pixels:,}. Use a smaller image or scale."
                )
            logger.info("Pipeline step 1: AI super-resolution")
            from app.services.enhancement_service import enhancement_service

            enhanced, sr_model, _, _ = enhancement_service.upscale_image(current_image, scale=enhance_scale)
            models_used.append(sr_model.split(" (")[0])
            sr_filename = f"pipe_sr_{uuid.uuid4().hex[:16]}.png"
            enhanced.save(self.output_dir / sr_filename, format="PNG")
            current_image = enhanced
            results["enhanced_filename"] = sr_filename
            results["enhanced_url"] = f"/api/v1/results/{sr_filename}"
            results["enhanced_size"] = f"{enhanced.width}x{enhanced.height}"
            results["steps_completed"].append("enhancement")

        # Step 2: Segmentation
        if do_segment:
            logger.info("Pipeline step 2: U-Net segmentation")
            mask_array, transparent_image, seg_meta = unet_model.segment(
                current_image, threshold=threshold
            )
            mask_filename = f"pipe_mask_{uuid.uuid4().hex[:16]}.png"
            transparent_filename = f"pipe_transparent_{uuid.uuid4().hex[:16]}.png"
            mask_path = self.output_dir / mask_filename
            transparent_path = self.output_dir / transparent_filename
            Image.fromarray(mask_array, mode="L").save(mask_path, format="PNG")
            transparent_image.save(transparent_path, format="PNG")
            results["mask_filename"] = mask_filename
            results["mask_url"] = f"/api/v1/results/{mask_filename}"
            results["transparent_filename"] = transparent_filename
            results["transparent_url"] = f"/api/v1/results/{transparent_filename}"
            results["steps_completed"].append("segmentation")
            models_used.append(seg_meta.get("model", "U2Net"))
            # Without a background edit, the cut-out is the pipeline's final result
            final_candidate = transparent_image

        # Step 3: Background editing
        if do_background_edit:
            logger.info("Pipeline step 3: Stable Diffusion background generation")
            from app.services.background_service import background_service, generation_lock

            with generation_lock:  # one diffusion run at a time
                output_image, _ = background_service.replace_background(
                    current_image,
                    prompt=bg_prompt,
                    negative_prompt=bg_negative_prompt,
                    num_inference_steps=bg_steps,
                    guidance_scale=bg_guidance_scale,
                    threshold=threshold,
                )
            final_filename = f"pipe_final_{uuid.uuid4().hex[:16]}.png"
            output_image.save(self.output_dir / final_filename, format="PNG")
            results["final_filename"] = final_filename
            results["final_url"] = f"/api/v1/results/{final_filename}"
            results["final_size"] = f"{output_image.width}x{output_image.height}"
            results["output_width"] = output_image.width
            results["output_height"] = output_image.height
            results["steps_completed"].append("background_edit")
            models_used.append("Stable Diffusion")
        else:
            # Final output: the cut-out if segmentation ran, otherwise the enhanced image
            final_image = final_candidate if final_candidate is not None else current_image
            if final_image.mode not in ("RGB", "RGBA"):
                final_image = final_image.convert("RGB")
            final_filename = f"pipe_final_{uuid.uuid4().hex[:16]}.png"
            final_image.save(self.output_dir / final_filename, format="PNG")
            results["final_filename"] = final_filename
            results["final_url"] = f"/api/v1/results/{final_filename}"
            results["final_size"] = f"{final_image.width}x{final_image.height}"
            results["output_width"] = final_image.width
            results["output_height"] = final_image.height

        results["model_used"] = " + ".join(models_used) if models_used else "none"

        duration = time.time() - start
        results["duration_seconds"] = round(duration, 3)
        results["parameters"] = {
            "do_enhance": do_enhance,
            "do_segment": do_segment,
            "do_background_edit": do_background_edit,
            "enhance_scale": enhance_scale if do_enhance else None,
            "threshold": threshold if do_segment else None,
            "bg_prompt": bg_prompt if do_background_edit else None,
        }
        results["message"] = f"Pipeline completed. Steps: {', '.join(results['steps_completed'])}."
        return results


pipeline_service = PipelineService()
