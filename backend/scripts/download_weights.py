"""Download pretrained weights used by the backend.

  * SwinIR-M checkpoints from the official release
    https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0
  * U2Net (ONNX) for background removal, from the rembg project
    https://github.com/danielgatis/rembg/releases/tag/v0.0.0

Usage (from the backend directory):
    python scripts/download_weights.py                 # everything (~900 MB)
    python scripts/download_weights.py --only sr u2net # just some groups

Groups: sr, denoise, jpeg, u2net. Files go to MODEL_CHECKPOINT_DIR
(default ../models/checkpoints); set it in .env to use another drive.
"""

import argparse
import sys
import urllib.request
from pathlib import Path

# Add backend to path
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.config import settings  # noqa: E402
from app.models.swinir.model import CHECKPOINT_MAP  # noqa: E402
from app.models.unet.model import get_u2net_path  # noqa: E402

SWINIR_RELEASE = "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0"
U2NET_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"


def _group_of(key: str) -> str:
    if key.startswith(("classical_sr", "real_sr")):
        return "sr"
    if key.startswith("denoise"):
        return "denoise"
    return "jpeg"


def download_file(url: str, dest: Path) -> bool:
    """Download url to dest via a temporary file, so partial downloads are never kept."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        print(f"  Downloading from: {url}")
        urllib.request.urlretrieve(url, str(tmp))
        tmp.replace(dest)
        print(f"  Saved to: {dest}")
        return True
    except Exception as e:
        print(f"  ERROR: Failed to download: {e}")
        tmp.unlink(missing_ok=True)
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--only", nargs="+", choices=["sr", "denoise", "jpeg", "u2net"],
        help="Download only these groups (default: all)",
    )
    args = parser.parse_args()
    groups = set(args.only or ["sr", "denoise", "jpeg", "u2net"])

    ckpt_dir = settings.checkpoint_path
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Pretrained Weights Downloader")
    print("=" * 60)
    print(f"Target directory: {ckpt_dir}\n")

    jobs = [
        (filename, f"{SWINIR_RELEASE}/{filename}", ckpt_dir / filename)
        for key, filename in CHECKPOINT_MAP.items()
        if _group_of(key) in groups
    ]
    if "u2net" in groups:
        existing = get_u2net_path()
        if existing.exists():
            print(f"[SKIP] u2net.onnx already available at {existing}")
        else:
            jobs.append(("u2net.onnx", U2NET_URL, existing))

    downloaded = skipped = failed = 0
    for filename, url, dest in jobs:
        if dest.exists():
            print(f"[SKIP] {filename} already exists.")
            skipped += 1
            continue
        print(f"[DOWNLOAD] {filename}")
        if download_file(url, dest):
            downloaded += 1
        else:
            failed += 1
        print()

    print("=" * 60)
    print(f"Summary: {downloaded} downloaded, {skipped} skipped, {failed} failed")

    if failed > 0:
        print("\nSome downloads failed. You can download manually from:")
        print("  https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0")
        print(f"  and place the .pth files in: {ckpt_dir}")

    print("\nNote: Stable Diffusion weights are downloaded automatically by diffusers (SD_ENABLE=True).")


if __name__ == "__main__":
    main()
