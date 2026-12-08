"""Security utilities for file handling, filename sanitization, and path safety."""

import os
import uuid
from pathlib import Path

from app.core.config import settings


def generate_safe_filename(original_filename: str) -> str:
    """Generate a unique, safe filename from an original filename.

    Strips directory components, replaces the name with a UUID prefix,
    and preserves the original extension.
    """
    # Strip any directory traversal attempts
    basename = os.path.basename(original_filename)
    _, ext = os.path.splitext(basename)
    ext = ext.lower()

    # Validate extension against allowed list
    allowed = settings.allowed_extensions_list
    ext_no_dot = ext.lstrip(".")
    if ext_no_dot not in allowed:
        ext = ".png"  # fallback

    safe_name = f"{uuid.uuid4().hex[:16]}{ext}"
    return safe_name


def is_safe_path(base_dir: Path, target: Path) -> bool:
    """Check that *target* is inside *base_dir* (prevents path traversal)."""
    try:
        base_resolved = base_dir.resolve()
        target_resolved = target.resolve()
        # Component-wise check: '/uploads_evil' must not pass for base '/uploads'
        return target_resolved != base_resolved and target_resolved.is_relative_to(base_resolved)
    except (ValueError, RuntimeError, OSError):
        return False


def validate_file_size(file_size: int) -> bool:
    """Return True if the file size is within the allowed limit."""
    return 0 < file_size <= settings.max_upload_size_bytes


def validate_file_extension(filename: str) -> bool:
    """Return True if the file extension is in the allowed list."""
    _, ext = os.path.splitext(filename)
    ext = ext.lstrip(".").lower()
    return ext in settings.allowed_extensions_list


def verify_image_content(filepath: str) -> bool:
    """Verify that the file is a genuine image by reading its header with PIL.

    Returns True only if Pillow can open and verify the image.
    """
    try:
        from PIL import Image

        with Image.open(filepath) as img:
            img.verify()
        return True
    except Exception:
        return False


def ensure_directory(path: Path) -> None:
    """Create the directory if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)
