"""Tests for SwinIR enhancement operations."""

import io
from PIL import Image


def _upload_test_image(client, width=128, height=128):
    """Helper: upload a test image and return safe_filename."""
    img = Image.new("RGB", (width, height))
    for x in range(min(width, 256)):
        for y in range(min(height, 256)):
            img.putpixel((x, y), (x % 256, y % 256, (x + y) % 256))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    response = client.post(
        "/api/v1/images/upload",
        files={"file": ("test.png", buf, "image/png")},
    )
    assert response.status_code == 200
    return response.json()["safe_filename"]


def test_swinir_architecture_loads():
    """Test that SwinIR architecture can be instantiated."""
    import torch
    from app.models.swinir.architecture import SwinIR

    model = SwinIR(
        upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6], embed_dim=96, num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=4, upsampler="pixelshuffle", resi_connection="1conv", task="real_sr"
    )
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 3, 128, 128)


def test_swinir_denoise_architecture():
    """Test SwinIR denoise mode (no upsampling)."""
    import torch
    from app.models.swinir.architecture import SwinIR

    model = SwinIR(
        upscale=1, in_chans=3, img_size=64, window_size=8, img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6], embed_dim=96, num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=4, upsampler="", resi_connection="1conv", task="denoise"
    )
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 3, 32, 32)
