"""Tests for Stable Diffusion background editing."""

import pytest


def test_sd_disabled_by_default(client):
    """Test that SD background generation is disabled by default."""
    # Upload an image first
    import io
    from PIL import Image

    img = Image.new("RGB", (64, 64), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    upload_resp = client.post(
        "/api/v1/images/upload",
        files={"file": ("test.png", buf, "image/png")},
    )
    assert upload_resp.status_code == 200
    filename = upload_resp.json()["safe_filename"]

    # Try background generation — should be 503 since SD is disabled
    response = client.post(
        "/api/v1/background/generate",
        json={
            "filename": filename,
            "prompt": "a beautiful mountain landscape",
            "num_inference_steps": 5,
        },
    )
    assert response.status_code == 503


def test_background_service_import():
    """Test that background service module imports correctly."""
    from app.services.background_service import background_service
    assert background_service is not None
