"""Regression tests for fixes to model configuration, pipeline output and validation."""

import io
from pathlib import Path

import pytest
from PIL import Image


def _upload(client, size=(96, 80), mode="RGB"):
    img = Image.new(mode, size, color=(120, 60, 200) if mode == "RGB" else None)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    r = client.post("/api/v1/images/upload", files={"file": ("t.png", buf, "image/png")})
    assert r.status_code == 200, r.text
    return r.json()["safe_filename"]


# ---- security -------------------------------------------------------------

def test_is_safe_path_rejects_sibling_prefix(tmp_path):
    from app.core.security import is_safe_path

    base = tmp_path / "uploads"
    base.mkdir()
    assert is_safe_path(base, base / "a.png")
    assert not is_safe_path(base, tmp_path / "uploads_evil" / "a.png")
    assert not is_safe_path(base, base / ".." / "x.png")


def test_traversal_filename_is_rejected(client):
    r = client.post("/api/v1/enhance/restore", json={"filename": "../../etc/passwd"})
    assert r.status_code in (400, 404)


# ---- SwinIR configuration ---------------------------------------------------

@pytest.mark.parametrize("task,upscale", [
    ("classical_sr", 2), ("real_sr", 2), ("real_sr", 4), ("denoise", 1), ("jpeg", 1),
])
def test_swinir_configs_build_and_run(task, upscale):
    """Every task config builds a network whose output has the expected shape."""
    import torch
    from app.models.swinir.architecture import SwinIR
    from app.models.swinir.model import TASK_CONFIGS

    c = TASK_CONFIGS[task]
    model = SwinIR(
        upscale=upscale, in_chans=c["in_chans"], img_size=c["img_size"],
        window_size=c["window_size"], img_range=c["img_range"], depths=[2],
        embed_dim=12, num_heads=[2], mlp_ratio=c["mlp_ratio"],
        upsampler=c["upsampler"], resi_connection="1conv", task=task,
    ).eval()
    ws = c["window_size"]
    x = torch.rand(1, 3, ws * 2, ws * 2)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 3, ws * 2 * upscale, ws * 2 * upscale)


def test_checkpoint_names_are_official_colour_models():
    from app.models.swinir.model import CHECKPOINT_MAP

    for key, name in CHECKPOINT_MAP.items():
        assert "SwinIR-M" in name
        if key.startswith("denoise"):
            assert "colorDN" in name
        if key == "jpeg":
            assert "colorCAR" in name


def test_denoise_variant_picks_nearest_level():
    from app.models.swinir.model import swinir_model

    assert swinir_model._resolve_variant("denoise", 1, 5) == 15
    assert swinir_model._resolve_variant("denoise", 1, 30) == 25
    assert swinir_model._resolve_variant("denoise", 1, 55) == 50


def test_swinir_cpu_guard_raises_unavailable(monkeypatch):
    from app.core.config import settings
    from app.models.swinir.model import swinir_model, SwinIRUnavailableError

    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "swinir_cpu_max_pixels", 100)
    with pytest.raises(SwinIRUnavailableError):
        swinir_model.enhance(Image.new("RGB", (20, 20)), task="classical_sr", scale=2)


# ---- U2Net --------------------------------------------------------------------

def test_u2net_path_respects_setting(monkeypatch, tmp_path):
    from app.core.config import settings
    from app.models.unet.model import get_u2net_path

    custom = tmp_path / "custom.onnx"
    monkeypatch.setattr(settings, "u2net_model_path", str(custom))
    assert get_u2net_path() == custom


# ---- enhancement / pipeline -----------------------------------------------------

def test_super_resolution_output_limit_returns_400(client, monkeypatch):
    from app.core.config import settings

    fn = _upload(client)
    monkeypatch.setattr(settings, "max_output_pixels", 1000)
    r = client.post("/api/v1/enhance/super-resolution", json={"filename": fn, "scale": 4})
    assert r.status_code == 400
    assert "limit" in r.json()["detail"]


def test_pipeline_requires_a_step(client):
    fn = _upload(client)
    r = client.post("/api/v1/pipeline/process", json={
        "filename": fn, "do_enhance": False, "do_segment": False, "do_background_edit": False,
    })
    assert r.status_code == 400


def test_pipeline_background_edit_disabled_returns_503(client):
    fn = _upload(client)
    r = client.post("/api/v1/pipeline/process", json={
        "filename": fn, "do_enhance": False, "do_segment": True,
        "do_background_edit": True, "bg_prompt": "a beach",
    })
    assert r.status_code == 503


def test_pipeline_segment_final_output_is_cutout(client):
    """With segmentation enabled the final image must be the transparent cut-out."""
    from app.core.config import settings

    fn = _upload(client)
    r = client.post("/api/v1/pipeline/process", json={
        "filename": fn, "do_enhance": True, "do_segment": True,
        "do_background_edit": False, "enhance_scale": 2,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["output_width"] == 192 and body["output_height"] == 160
    with Image.open(Path(settings.output_path) / body["output_filename"]) as out:
        assert out.mode == "RGBA"
    assert "+" in body["model_used"]


def test_background_generate_missing_file_404(client, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "sd_enable", True)
    r = client.post("/api/v1/background/generate", json={"filename": "missing.png", "prompt": "x"})
    assert r.status_code == 404


# ---- super-resolution targets / Real-ESRGAN -----------------------------------------

def test_sr_4k_target_dimensions(client):
    fn = _upload(client, size=(96, 80))
    r = client.post("/api/v1/enhance/super-resolution",
                    json={"filename": fn, "target_long_side": 3840, "model": "auto"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["output_width"], body["output_height"]) == (3840, 3200)
    assert "3840px long side" in body["message"]


def test_sr_target_not_larger_than_image_is_400(client):
    fn = _upload(client, size=(400, 300))
    r = client.post("/api/v1/enhance/super-resolution", json={"filename": fn, "target_long_side": 300})
    assert r.status_code == 400


def test_realesrgan_network_shape():
    import torch
    from app.models.realesrgan.model import SRVGGNetCompact

    net = SRVGGNetCompact(num_conv=2).eval()
    with torch.no_grad():
        y = net(torch.rand(1, 3, 10, 12))
    assert y.shape == (1, 3, 40, 48)


# ---- background replacement ---------------------------------------------------------------

def test_replace_background_composites_original_subject(monkeypatch):
    import numpy as np
    from app.services import background_service as bs

    img = Image.new("RGB", (300, 200), (10, 20, 30))
    calls = {}

    def fake_inpaint(image, mask, prompt, *a, progress=None, **k):
        calls["size"] = image.size
        if progress:
            progress(1, 1)
        return Image.new("RGB", image.size, (255, 0, 0)), {"model": "fake", "steps": 1}

    def fake_segment(image, threshold=0.5):
        m = np.zeros((image.height, image.width), np.uint8)
        m[50:150, 100:200] = 255  # subject box
        rgba = image.convert("RGBA")
        rgba.putalpha(Image.fromarray(m))
        return m, rgba, {"model": "fake-seg"}

    monkeypatch.setattr(bs.sd_model, "_pipe", object())  # pretend loaded
    monkeypatch.setattr(bs.sd_model, "generate", fake_inpaint)
    monkeypatch.setattr(bs.sd_model, "effective_settings", lambda s, g: (s, g))
    monkeypatch.setattr(bs.unet_model, "segment", fake_segment)
    stages = []
    out, meta = bs.background_service.replace_background(img, "beach", on_stage=lambda f, t: stages.append(t))

    assert out.size == (300, 200)
    assert calls["size"][0] % 8 == 0 and calls["size"][1] % 8 == 0
    assert abs(calls["size"][0] / calls["size"][1] - 1.5) < 0.05  # aspect ratio kept
    a = np.array(out)
    assert tuple(a[100, 150]) == (10, 20, 30)   # subject = original pixels
    assert tuple(a[10, 10]) == (255, 0, 0)      # background = generated
    assert any("step" in s for s in stages)


def test_background_job_reports_stage(client, monkeypatch):
    import time
    from app.core.config import settings
    from app.api.routes import background as route

    monkeypatch.setattr(settings, "sd_enable", True)

    def fake_generate(filename, prompt, negative_prompt, num_inference_steps, guidance_scale, seed, on_stage=None):
        on_stage(0.5, "Generating background: step 3/6")
        return {"success": True, "operation": "background_generation", "output_filename": "x.png",
                "output_url": "/api/v1/results/x.png", "duration_seconds": 0.1,
                "model_used": "fake", "prompt": prompt, "message": "ok"}

    monkeypatch.setattr(route.background_service, "generate_background", fake_generate)
    fn = _upload(client)
    job = client.post("/api/v1/background/generate", json={"filename": fn, "prompt": "beach"}).json()
    for _ in range(50):
        st = client.get(f"/api/v1/background/status/{job['job_id']}").json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert st["status"] == "completed", st
    assert st["stage"] == "Done" and st["elapsed_seconds"] is not None


def test_16bit_png_is_scaled_not_clipped(tmp_path):
    import numpy as np
    from app.utils.image_utils import load_image

    arr = (np.linspace(0, 65535, 64 * 64).reshape(64, 64)).astype(np.uint16)
    p = tmp_path / "g16.png"
    Image.fromarray(arr).save(p)
    img = load_image(p)
    a = np.asarray(img.convert("RGB"))
    assert img.mode == "L"
    assert a.min() == 0 and a.max() == 255 and 100 < a.mean() < 155  # not washed out


def test_delete_history_removes_result_file(client):
    from app.core.config import settings

    fn = _upload(client)
    r = client.post("/api/v1/enhance/restore", json={"filename": fn})
    out = settings.output_path / r.json()["output_filename"]
    assert out.exists()
    rid = client.get("/api/v1/history?limit=1").json()["items"][0]["id"]
    assert client.delete(f"/api/v1/history/{rid}").status_code == 200
    assert not out.exists()
