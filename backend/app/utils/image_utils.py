"""Image utility functions for validation, conversion, and processing."""

import io
from PIL import Image

from app.core.config import settings


def get_image_dimensions(filepath: str):
    """Return (width, height) of an image file."""
    with Image.open(filepath) as img:
        w, h = img.size
        # EXIF orientations 5-8 rotate by 90°, swapping the displayed width/height
        if img.getexif().get(0x0112, 1) in (5, 6, 7, 8):
            return h, w
        return w, h


def validate_image_dimensions(filepath: str) -> bool:
    """Check that the image dimensions are within allowed limits."""
    w, h = get_image_dimensions(filepath)
    return w <= settings.max_image_width and h <= settings.max_image_height


def get_file_size(filepath: str) -> int:
    """Return file size in bytes."""
    import os

    return os.path.getsize(filepath)


def convert_to_png(source_path: str, output_path: str) -> None:
    """Convert an image to PNG format."""
    with Image.open(source_path) as img:
        img.save(output_path, format="PNG")


def load_image(filepath) -> Image.Image:
    """Open an image fully into memory (closing the file) and apply its EXIF
    orientation, so photos taken in portrait mode are not processed sideways."""
    from PIL import ImageOps

    with Image.open(filepath) as img:
        img = ImageOps.exif_transpose(img)
        img.load()
        img = img.copy()
    # 16-bit / 32-bit greyscale (e.g. 16-bit PNG scans): scale to 8-bit instead of clipping,
    # which would otherwise turn the image almost white
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        import numpy as np

        arr = np.asarray(img, dtype=np.float64)
        if img.mode == "F":
            lo, hi = float(arr.min()), float(arr.max())  # float data has no fixed range
        elif img.mode.startswith("I;16") or arr.max() > 255:
            lo, hi = 0.0, 65535.0  # 16-bit data: keep the original brightness/contrast
        else:
            lo, hi = 0.0, 255.0
        arr = (arr - lo) / max(hi - lo, 1e-9) * 255.0
        img = Image.fromarray(arr.clip(0, 255).round().astype(np.uint8), mode="L")
    return img
