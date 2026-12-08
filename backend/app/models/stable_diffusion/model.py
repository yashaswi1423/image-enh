"""Stable Diffusion wrapper for prompt-based background generation.

Two modes (SD_MODE):
  * "full"  — SD 1.5 inpainting (SD_MODEL) + LCM-LoRA (4-8 steps). Best quality; needs a GPU
              or ~5 GB of free RAM on CPU (float32 weights are ~4.3 GB).
  * "light" — BK-SDM-Tiny (SD_LIGHT_MODEL), a compressed SD 1.x text-to-image model (~1.8 GB).
              Generates the new background scene; the original subject is composited on top
              by the background service. Practical on CPU laptops with limited memory.
  * "auto"  — "full" when CUDA is available or enough RAM is free, otherwise "light".

Both modes use the tiny autoencoder TAESD (SD_TINY_VAE) to cut memory and time, and the
pipeline is unloaded after SD_IDLE_UNLOAD_SECONDS so it does not hold RAM while unused.
"""

import logging
import threading
from typing import Callable, Optional, Tuple

from PIL import Image

from app.core.config import settings

logger = logging.getLogger(__name__)

try:
    import torch
    _TORCH_AVAILABLE = True
except (ImportError, OSError):
    _TORCH_AVAILABLE = False
    logger.warning("PyTorch unavailable — Stable Diffusion will be disabled.")

# Repositories that were moved on the Hugging Face Hub
_MOVED_REPOS = {
    "runwayml/stable-diffusion-inpainting": "stable-diffusion-v1-5/stable-diffusion-inpainting",
}

LCM_LORA_REPO = "latent-consistency/lcm-lora-sdv1-5"
TINY_VAE_REPO = "madebyollin/taesd"

# Approximate RAM needed to run each mode in float32 on CPU (weights + activations)
FULL_MODE_RAM_GB = 5.0

ProgressCallback = Callable[[int, int], None]


def _available_ram_gb() -> float:
    try:
        import psutil

        return psutil.virtual_memory().available / 1e9
    except Exception:
        return 0.0


class StableDiffusionModel:
    """Lazy-loading Stable Diffusion wrapper with full (inpainting) and light (text-to-image) modes."""

    def __init__(self):
        self._pipe = None
        self._device: str = "cpu"
        self._model_name: str = ""
        self._mode: Optional[str] = None
        self._lcm = False
        self._lock = threading.RLock()
        self._unload_timer: Optional[threading.Timer] = None

    # ---- state -----------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    @property
    def device(self) -> str:
        return self._device

    @property
    def mode(self) -> Optional[str]:
        return self._mode

    def resolve_mode(self) -> str:
        """Decide which mode to load (without loading anything)."""
        mode = settings.sd_mode.lower()
        if mode in ("full", "light"):
            return mode
        if settings.get_device() == "cuda":
            return "full"
        return "full" if _available_ram_gb() >= FULL_MODE_RAM_GB else "light"

    def _repo_for(self, mode: str) -> str:
        if mode == "light":
            return settings.sd_light_model
        return _MOVED_REPOS.get(settings.sd_model, settings.sd_model)

    def is_cached(self, mode: Optional[str] = None) -> bool:
        """True if the model for *mode* is already downloaded (loading won't download GBs)."""
        try:
            from huggingface_hub import try_to_load_from_cache

            repo = self._repo_for(mode or self.resolve_mode())
            path = try_to_load_from_cache(repo, "model_index.json", cache_dir=settings.sd_cache_dir or None)
            return isinstance(path, str)
        except Exception:
            return False

    # ---- loading -----------------------------------------------------------------

    def load(self) -> None:
        with self._lock:
            self._cancel_unload()
            if self._pipe is not None:
                return
            if not settings.sd_enable:
                raise RuntimeError("Stable Diffusion is disabled. Set SD_ENABLE=True in .env to enable.")
            if not _TORCH_AVAILABLE:
                raise RuntimeError("PyTorch is not available on this system. Stable Diffusion requires PyTorch.")

            self._device = settings.get_device()
            mode = self.resolve_mode()
            repo = self._repo_for(mode)
            cache_dir = settings.sd_cache_dir or None

            if self._device == "cuda":
                torch_dtype = torch.float16
            else:
                torch_dtype = torch.bfloat16 if settings.sd_cpu_dtype == "bfloat16" else torch.float32

            logger.info(f"Loading Stable Diffusion ({mode} mode): {repo} on {self._device} ({torch_dtype})")

            from diffusers import AutoencoderTiny

            kwargs = {
                "torch_dtype": torch_dtype,
                "safety_checker": None,
                "requires_safety_checker": False,
                "cache_dir": cache_dir,
            }
            if settings.sd_tiny_vae:
                # Passing the VAE also skips downloading the full one
                kwargs["vae"] = AutoencoderTiny.from_pretrained(TINY_VAE_REPO, torch_dtype=torch_dtype, cache_dir=cache_dir)
            if self._device == "cuda" and mode == "full":
                kwargs["variant"] = "fp16"  # half-size download for GPU inference

            try:
                if mode == "light":
                    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

                    pipe = StableDiffusionPipeline.from_pretrained(repo, **kwargs)
                    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
                else:
                    from diffusers import StableDiffusionInpaintPipeline

                    pipe = StableDiffusionInpaintPipeline.from_pretrained(repo, **kwargs)
            except Exception as e:
                raise RuntimeError(
                    f"Could not load Stable Diffusion model '{repo}': {e}. The first run downloads "
                    "the model (1.8-4 GB); check your internet connection and free disk space "
                    "(SD_CACHE_DIR sets the download folder)."
                ) from e

            self._lcm = False
            if mode == "full" and settings.sd_use_lcm:
                try:
                    from diffusers import LCMScheduler

                    pipe.load_lora_weights(LCM_LORA_REPO, cache_dir=cache_dir)
                    pipe.fuse_lora()
                    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
                    self._lcm = True
                    logger.info("LCM-LoRA enabled: few-step generation.")
                except Exception as e:  # e.g. peft missing or no internet
                    logger.warning(f"LCM-LoRA unavailable, using standard sampling (slower): {e}")

            pipe.set_progress_bar_config(disable=True)
            if self._device == "cuda" and settings.sd_low_vram:
                pipe.enable_model_cpu_offload()
            else:
                pipe = pipe.to(self._device)
                pipe.enable_attention_slicing("max")  # lowest peak memory

            self._pipe = pipe
            self._mode = mode
            self._model_name = repo
            logger.info(f"Stable Diffusion loaded ({mode} mode).")

    def _cancel_unload(self) -> None:
        if self._unload_timer is not None:
            self._unload_timer.cancel()
            self._unload_timer = None

    def schedule_unload(self) -> None:
        """Free the pipeline's RAM after a period of inactivity."""
        if settings.sd_idle_unload_seconds <= 0:
            return
        with self._lock:
            self._cancel_unload()
            self._unload_timer = threading.Timer(settings.sd_idle_unload_seconds, self.unload)
            self._unload_timer.daemon = True
            self._unload_timer.start()

    # ---- generation ------------------------------------------------------------------

    def effective_settings(self, steps: int, guidance: float) -> Tuple[int, float]:
        """Map the requested quality onto each sampler's useful range.

        The API takes LCM-style values (steps 2-8, guidance 1-2). LCM uses them directly;
        the light model's multistep sampler needs ~2.5x the steps and classic CFG guidance.
        """
        mode = self._mode or self.resolve_mode()
        if mode == "light":
            return max(8, min(int(round(steps * 2.5)), 25)), (guidance if guidance >= 3 else 7.0)
        if self._lcm or (self._pipe is None and settings.sd_use_lcm):
            return max(2, min(steps, 8)), max(1.0, min(guidance, 2.0))
        return steps, guidance

    def generate(
        self,
        image: Image.Image,
        mask: Image.Image,
        prompt: str,
        negative_prompt: str = "",
        num_inference_steps: int = 6,
        guidance_scale: float = 1.5,
        seed: Optional[int] = None,
        progress: Optional[ProgressCallback] = None,
    ) -> Tuple[Image.Image, dict]:
        """Produce a new background at the working size of *image* (multiples of 8).

        full mode inpaints the white area of *mask*; light mode generates the whole scene
        from the prompt (the caller composites the subject on top)."""
        with self._lock:
            self.load()
            steps, guidance = self.effective_settings(num_inference_steps, guidance_scale)
            w, h = image.size
            generator = torch.Generator(device="cuda" if self._device == "cuda" else "cpu")
            if seed is not None:
                generator = generator.manual_seed(seed)
            else:
                generator = None

            def on_step_end(pipe, step, timestep, callback_kwargs):
                if progress:
                    progress(step + 1, steps)
                return callback_kwargs

            common = dict(
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                width=w,
                height=h,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
                callback_on_step_end=on_step_end,
            )
            try:
                with torch.inference_mode():
                    if self._mode == "light":
                        result = self._pipe(**common)
                    else:
                        result = self._pipe(image=image.convert("RGB"), mask_image=mask.convert("L"), **common)
            finally:
                self.schedule_unload()

            metadata = {
                "model": self._model_name + (" + LCM-LoRA" if self._lcm else ""),
                "mode": self._mode,
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "steps": steps,
                "guidance_scale": guidance,
                "seed": seed,
                "device": self._device,
                "working_size": f"{w}x{h}",
            }
            return result.images[0], metadata

    def unload(self):
        with self._lock:
            self._cancel_unload()
            if self._pipe is not None:
                logger.info("Unloading Stable Diffusion to free memory.")
                del self._pipe
                self._pipe = None
                self._mode = None
                import gc

                gc.collect()
                if _TORCH_AVAILABLE and self._device == "cuda":
                    torch.cuda.empty_cache()


sd_model = StableDiffusionModel()
