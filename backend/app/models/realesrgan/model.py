"""Real-ESRGAN compact model (SRVGGNetCompact) — fast AI super-resolution.

SwinIR gives the best quality but costs ~1 ms per input pixel on a laptop CPU,
so producing a 4K image with it takes many minutes. The Real-ESRGAN
"realesr-general-x4v3" model is a small (1.2 M parameter) convolutional network
trained on real-world degradations; it is roughly 20x faster on CPU and is used
for inputs that are too large for SwinIR.

Reference:
  Wang, X., Xie, L., Dong, C., & Shan, Y. (2021). "Real-ESRGAN: Training Real-World
  Blind Super-Resolution with Pure Synthetic Data." ICCVW 2021.
  Weights: https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0 (BSD-3-Clause)
"""

import logging
import os
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from app.core.config import settings

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except (ImportError, OSError):
    _TORCH_AVAILABLE = False

CHECKPOINT_NAME = "realesr-general-x4v3.pth"
CHECKPOINT_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
NATIVE_SCALE = 4


if _TORCH_AVAILABLE:

    class SRVGGNetCompact(nn.Module):
        """Plain VGG-style network: convs at low resolution + pixel shuffle, with a
        nearest-neighbour upsampled residual."""

        def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
            super().__init__()
            self.upscale = upscale
            self.body = nn.ModuleList()
            self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
            for _ in range(num_conv):
                self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
                self.body.append(nn.PReLU(num_parameters=num_feat))
            self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
            self.upsampler = nn.PixelShuffle(upscale)

        def forward(self, x):
            out = x
            for layer in self.body:
                out = layer(out)
            out = self.upsampler(out)
            return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


class RealESRGANModel:
    """Lazy-loading wrapper around the compact Real-ESRGAN x4 model."""

    def __init__(self):
        self._model = None
        self._device = "cpu"

    @property
    def checkpoint_path(self):
        return settings.checkpoint_path / CHECKPOINT_NAME

    @property
    def is_available(self) -> bool:
        return _TORCH_AVAILABLE and self.checkpoint_path.exists()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> str:
        return self._device

    def load(self) -> None:
        if self._model is not None:
            return
        if not _TORCH_AVAILABLE:
            raise FileNotFoundError("PyTorch is not available; Real-ESRGAN requires PyTorch.")
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Real-ESRGAN checkpoint not found at {self.checkpoint_path}. "
                "Run scripts/download_weights.py --only sr to download it."
            )
        model = SRVGGNetCompact()
        state = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=True)
        state = state.get("params_ema", state.get("params", state))
        model.load_state_dict(state, strict=True)
        self._device = settings.get_device()
        self._model = model.eval().to(self._device)
        logger.info(f"Real-ESRGAN compact loaded on {self._device}")

    def _infer(self, x, tile: int, pad: int = 40):
        """Tiled inference. Convs only have a small receptive field, so tiles with a
        padded border stitch together without visible seams."""
        _, _, h, w = x.shape
        if h <= tile and w <= tile:
            return self._model(x)
        s = NATIVE_SCALE
        out = torch.zeros((1, 3, h * s, w * s), dtype=x.dtype, device=x.device)
        for y in range(0, h, tile):
            for x0 in range(0, w, tile):
                y1, x1 = min(y + tile, h), min(x0 + tile, w)
                py0, px0 = max(y - pad, 0), max(x0 - pad, 0)
                py1, px1 = min(y1 + pad, h), min(x1 + pad, w)
                res = self._model(x[:, :, py0:py1, px0:px1])
                oy, ox = (y - py0) * s, (x0 - px0) * s
                out[:, :, y * s:y1 * s, x0 * s:x1 * s] = res[:, :, oy:oy + (y1 - y) * s, ox:ox + (x1 - x0) * s]
        return out

    def upscale(self, image: Image.Image, tile: Optional[int] = 400) -> Tuple[Image.Image, dict]:
        """Upscale an image by 4x. Returns (image, metadata)."""
        self.load()
        rgb = image.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self._device)
        with torch.inference_mode():
            y = self._infer(x, tile or 10_000)
        y = y.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        out = Image.fromarray((y * 255.0).round().astype(np.uint8), mode="RGB")
        return out, {"model": "Real-ESRGAN (realesr-general-x4v3)", "checkpoint": os.path.basename(str(self.checkpoint_path))}


realesrgan_model = RealESRGANModel()
