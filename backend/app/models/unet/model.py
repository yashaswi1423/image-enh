"""Segmentation model — uses U2Net via ONNX Runtime for accurate background removal.

U2Net is the same model used by industry tools like remove.bg. It runs entirely
on CPU via onnxruntime (no PyTorch required) and produces clean alpha mattes.

Model file: u2net.onnx (176 MB). Location is configured with U2NET_MODEL_PATH;
by default it is looked up in MODEL_CHECKPOINT_DIR, then in the legacy
D:/u2net_models/ folder. scripts/download_weights.py downloads it.
Falls back to multi-pass GrabCut if the ONNX model is not available.
"""

import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from app.core.config import settings

logger = logging.getLogger(__name__)

_LEGACY_U2NET_PATH = Path("D:/u2net_models/u2net.onnx")


def get_u2net_path() -> Path:
    """Resolve the U2Net ONNX file: explicit setting > checkpoint dir > legacy D: path."""
    if settings.u2net_model_path:
        return Path(settings.u2net_model_path)
    candidate = settings.checkpoint_path / "u2net.onnx"
    if candidate.exists() or not _LEGACY_U2NET_PATH.exists():
        return candidate
    return _LEGACY_U2NET_PATH

try:
    import torch
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except (ImportError, OSError):
    _TORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# U2Net inference (pure onnxruntime — no torch needed)
# ---------------------------------------------------------------------------

_ort_session = None  # cached globally


def _get_ort_session():
    """Load and cache the U2Net ONNX session."""
    global _ort_session
    if _ort_session is not None:
        return _ort_session
    model_path = get_u2net_path()
    if not model_path.exists():
        raise FileNotFoundError(f"U2Net model not found at {model_path}")
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        _ort_session = sess
        logger.info(f"U2Net ONNX loaded from {model_path}")
        return sess
    except Exception as e:
        raise RuntimeError(f"Failed to load U2Net ONNX: {e}") from e


def _u2net_segment(image: Image.Image) -> np.ndarray:
    """Run U2Net inference and return a float32 mask [H, W] in range [0, 1]."""
    sess = _get_ort_session()
    input_name = sess.get_inputs()[0].name

    orig_w, orig_h = image.size

    # U2Net expects 320x320 RGB input, normalised with ImageNet stats
    img_320 = image.convert("RGB").resize((320, 320), Image.LANCZOS)
    img_np = np.array(img_320, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_np = (img_np - mean) / std
    img_tensor = img_np.transpose(2, 0, 1)[np.newaxis]  # [1, 3, 320, 320]

    # Run inference — first output is the main prediction
    outputs = sess.run(None, {input_name: img_tensor})
    # The exported U2Net already applies a sigmoid, so this is a probability map
    pred = outputs[0][0, 0].astype(np.float32)  # [320, 320]

    # Normalise to [0, 1] (same post-processing as the reference implementation)
    pred_min, pred_max = pred.min(), pred.max()
    if pred_max - pred_min > 1e-6:
        pred = (pred - pred_min) / (pred_max - pred_min)

    # Resize back to original dimensions
    pred_pil = Image.fromarray((pred * 255).astype(np.uint8), mode="L")
    pred_pil = pred_pil.resize((orig_w, orig_h), Image.LANCZOS)
    mask_float = np.array(pred_pil, dtype=np.float32) / 255.0

    return mask_float


# ---------------------------------------------------------------------------
# GrabCut fallback (when U2Net model is unavailable)
# ---------------------------------------------------------------------------

def _grabcut_segment(image: Image.Image) -> np.ndarray:
    """Multi-pass GrabCut fallback — returns float32 mask [H, W] in [0, 1]."""
    orig_w, orig_h = image.size

    # GrabCut needs at least 300px to be reliable
    MIN_DIM = 300
    scale = 1.0
    work = image.convert("RGB")
    if min(orig_w, orig_h) < MIN_DIM:
        scale = MIN_DIM / min(orig_w, orig_h)
        work = work.resize((int(orig_w * scale), int(orig_h * scale)), Image.LANCZOS)

    img_rgb = np.array(work)
    h, w = img_rgb.shape[:2]

    # Edge-saliency to find tight rect
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.GaussianBlur(np.sqrt(sx**2 + sy**2), (25, 25), 0)
    edge = (edge / (edge.max() + 1e-8) * 255).astype(np.uint8)
    _, sal = cv2.threshold(edge, 30, 255, cv2.THRESH_BINARY)
    sal = cv2.dilate(sal, np.ones((15, 15), np.uint8), iterations=2)
    coords = cv2.findNonZero(sal)
    if coords is not None and len(coords) > 100:
        x1, y1, bw, bh = cv2.boundingRect(coords)
        m = max(10, int(min(w, h) * 0.03))
        x1 = max(1, x1 - m); y1 = max(1, y1 - m)
        x2 = min(w - 2, x1 + bw + m * 2); y2 = min(h - 2, y1 + bh + m * 2)
        rect = (x1, y1, x2 - x1, y2 - y1)
    else:
        mx, my = max(2, int(w * 0.08)), max(2, int(h * 0.08))
        rect = (mx, my, w - mx * 2, h - my * 2)

    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img_rgb, mask, rect, bgd, fgd, 8, cv2.GC_INIT_WITH_RECT)
    except Exception:
        mask[:] = cv2.GC_PR_FGD

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    k_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_c), cv2.MORPH_OPEN, k_o)

    # Keep largest component
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n > 1:
        fg = np.where(labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])), 255, 0).astype(np.uint8)

    # Resize back if upsampled
    if scale != 1.0:
        fg = np.array(Image.fromarray(fg).resize((orig_w, orig_h), Image.LANCZOS))
        fg = np.where(fg > 128, 255, 0).astype(np.uint8)

    return fg.astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# Public segment function
# ---------------------------------------------------------------------------

def run_segmentation(image: Image.Image, threshold: float = 0.5) -> Tuple[np.ndarray, Image.Image, dict]:
    """Segment foreground from background.

    Returns:
        mask_array   : uint8 [H, W], 0=background 255=foreground
        transparent  : RGBA PIL image with background removed
        metadata     : dict with model info
    """
    try:
        mask_float = _u2net_segment(image)
        model_name = "U2Net"
        logger.info("U2Net inference completed.")
    except Exception as e:
        logger.warning(f"U2Net failed ({e}), falling back to GrabCut.")
        mask_float = _grabcut_segment(image)
        model_name = "GrabCut (fallback)"

    # Apply threshold
    mask_binary = (mask_float > threshold).astype(np.uint8) * 255

    # Clean up with light morphology
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_binary = cv2.morphologyEx(mask_binary, cv2.MORPH_CLOSE, k)
    mask_binary = cv2.morphologyEx(mask_binary, cv2.MORPH_OPEN,  k)

    # Feather edges slightly
    alpha = cv2.GaussianBlur(mask_binary, (5, 5), 1)
    alpha = np.where(mask_binary > 0, np.maximum(alpha.astype(np.uint8), 180), 0).astype(np.uint8)

    # Build RGBA transparent image
    rgba = np.array(image.convert("RGBA"))
    rgba[:, :, 3] = alpha
    transparent = Image.fromarray(rgba, mode="RGBA")

    metadata = {
        "model": model_name,
        "checkpoint": str(get_u2net_path()) if model_name == "U2Net" else "none",
        "threshold": threshold,
        "device": "cpu (onnxruntime)",
    }
    return mask_binary, transparent, metadata


# ---------------------------------------------------------------------------
# UNetModel class (kept for API compatibility)
# ---------------------------------------------------------------------------

class UNetModel:
    """Wrapper that exposes run_segmentation() through the existing service API."""

    def __init__(self):
        self._device = "cpu"

    @property
    def is_loaded(self) -> bool:
        return get_u2net_path().exists()

    @property
    def device(self) -> str:
        return self._device

    def load(self):
        pass  # lazy — loaded on first call

    def segment(self, image: Image.Image, threshold: float = 0.5) -> Tuple[np.ndarray, Image.Image, dict]:
        return run_segmentation(image, threshold)

    def unload(self):
        global _ort_session
        _ort_session = None


unet_model = UNetModel()
