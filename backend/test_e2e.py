"""End-to-end test — uploads a real-looking image and runs every endpoint."""
import io
import json
import sys
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

BASE = "http://127.0.0.1:8000"
PASS = []
FAIL = []

def ok(name):
    PASS.append(name)
    print(f"  PASS  {name}")

def fail(name, reason):
    FAIL.append(name)
    print(f"  FAIL  {name}: {reason}")

def post_json(path, data):
    body = json.dumps(data).encode()
    req = urllib.request.Request(
        BASE + path, data=body,
        headers={"Content-Type": "application/json"}
    )
    r = urllib.request.urlopen(req)
    return json.loads(r.read())

def upload_image(w=400, h=500):
    # Realistic-ish image: gradient background + filled ellipse (simulates a person)
    img = Image.new("RGB", (w, h), (200, 210, 220))
    d = ImageDraw.Draw(img)
    for y in range(h):
        v = int(180 + (y / h) * 40)
        d.line([(0, y), (w, y)], fill=(v, v+5, v+10))
    # Head + body
    d.ellipse([w//2-60, 20, w//2+60, 150], fill=(220, 170, 130))   # head
    d.rectangle([w//2-80, 150, w//2+80, h-20], fill=(70, 90, 150))  # body
    buf = io.BytesIO()
    img.save(buf, "PNG")
    bnd = "----E2EBoundary"
    body = (
        f"--{bnd}\r\nContent-Disposition: form-data; name=\"file\"; "
        f"filename=\"e2e.png\"\r\nContent-Type: image/png\r\n\r\n"
    ).encode() + buf.getvalue() + f"\r\n--{bnd}--\r\n".encode()
    req = urllib.request.Request(
        BASE + "/api/v1/images/upload", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={bnd}"}
    )
    return json.loads(urllib.request.urlopen(req).read())

print("\n=== Image Enhancement System — End-to-End Test ===\n")

# 1. Health
try:
    r = json.loads(urllib.request.urlopen(BASE + "/api/v1/health").read())
    assert r["status"] == "healthy"
    ok(f"health  device={r['device']}")
except Exception as e:
    fail("health", e); sys.exit(1)

# 2. Upload
try:
    up = upload_image()
    fn = up["safe_filename"]
    assert fn
    ok(f"upload  {fn}  {up['width']}x{up['height']}")
except Exception as e:
    fail("upload", e); sys.exit(1)

# 3. Serve uploaded file
try:
    r = urllib.request.urlopen(BASE + f"/api/v1/uploads/{fn}")
    assert r.status == 200
    ct = r.headers.get("content-type", "")
    ok(f"serve_upload  status={r.status} content-type={ct}")
except Exception as e:
    fail("serve_upload", e)

# 4. Super-resolution x2
try:
    r = post_json("/api/v1/enhance/super-resolution", {"filename": fn, "scale": 2})
    assert r["success"]
    ok(f"super_res  {r['output_width']}x{r['output_height']}  model={r['model_used']}")
    sr_fn = r["output_filename"]
except Exception as e:
    fail("super_res", e); sr_fn = None

# 5. Serve result
if sr_fn:
    try:
        r = urllib.request.urlopen(BASE + f"/api/v1/results/{sr_fn}")
        assert r.status == 200
        ok(f"serve_result  status={r.status}")
    except Exception as e:
        fail("serve_result", e)

# 6. Denoise
try:
    r = post_json("/api/v1/enhance/denoise", {"filename": fn, "noise_level": 25})
    assert r["success"]
    ok(f"denoise  model={r['model_used']}")
except Exception as e:
    fail("denoise", e)

# 7. Restore
try:
    r = post_json("/api/v1/enhance/restore", {"filename": fn})
    assert r["success"]
    ok(f"restore  model={r['model_used']}")
except Exception as e:
    fail("restore", e)

# 8. Background remove (U2Net)
try:
    r = post_json("/api/v1/background/remove", {"filename": fn, "threshold": 0.5, "edge_refinement": True})
    assert r["success"]
    # Verify the transparent PNG is real RGBA
    tr_url = BASE + r["transparent_url"]
    tr_data = urllib.request.urlopen(tr_url).read()
    img = Image.open(io.BytesIO(tr_data))
    assert img.mode == "RGBA", f"Expected RGBA, got {img.mode}"
    alpha = np.array(img)[:, :, 3]
    fg_pct = 100 * np.sum(alpha > 128) / alpha.size
    ok(f"bg_remove  model={r['model_used']}  fg={fg_pct:.1f}%  time={r['duration_seconds']}s")
except Exception as e:
    fail("bg_remove", e)

# 9. Segment
try:
    r = post_json("/api/v1/segment", {"filename": fn, "threshold": 0.5})
    assert r["success"]
    ok(f"segment  model={r['model_used']}")
except Exception as e:
    fail("segment", e)

# 10. Pipeline
try:
    r = post_json("/api/v1/pipeline/process", {
        "filename": fn, "do_enhance": True, "do_segment": True,
        "do_background_edit": False, "enhance_scale": 2, "threshold": 0.5,
        "bg_prompt": "", "bg_negative_prompt": "", "bg_steps": 20, "bg_guidance_scale": 7.5,
    })
    assert r["success"]
    ok(f"pipeline  {r['message'][:60]}")
except Exception as e:
    fail("pipeline", e)

# 11. History
try:
    r = json.loads(urllib.request.urlopen(BASE + "/api/v1/history").read())
    assert r["total"] > 0
    # Confirm parameters are dicts (not raw string)
    for item in r["items"][:5]:
        if item["parameters"] is not None:
            assert isinstance(item["parameters"], dict), f"parameters is {type(item['parameters'])}: {item['parameters']!r}"
    ok(f"history  total={r['total']}  parameters_ok=True")
except Exception as e:
    fail("history", e)

# 12. Models endpoint
try:
    r = json.loads(urllib.request.urlopen(BASE + "/api/v1/models").read())
    names = {m["name"] for m in r["models"]}
    assert {"SwinIR", "U-Net", "Stable Diffusion"} <= names, names
    ok(f"models  count={len(r['models'])}  device={r['device']}")
except Exception as e:
    fail("models", e)

print(f"\n{'='*48}")
print(f"  Passed: {len(PASS)}/{len(PASS)+len(FAIL)}")
if FAIL:
    print(f"  Failed: {', '.join(FAIL)}")
    sys.exit(1)
else:
    print("  ALL TESTS PASSED")
