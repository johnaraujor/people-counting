"""Download the sample pedestrian videos into data/.

    python scripts/download_samples.py

Clips are free stock footage from Pexels (Pexels licence, no attribution required).
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SAMPLES = {
    # Static camera at a tram stop: people approach the camera at a range of distances.
    "crowd_street.mp4": "https://videos.pexels.com/video-files/5021553/5021553-hd_1920_1080_30fps.mp4",
    # Pedestrians crossing a plaza left to right, with a busy street behind them.
    "street_walk.mp4": "https://videos.pexels.com/video-files/3552510/3552510-hd_1920_1080_30fps.mp4",
}


def report(count: int, block_size: int, total: int) -> None:
    if total <= 0:
        return
    done = min(count * block_size, total)
    print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in SAMPLES.items():
        target = DATA_DIR / name
        if target.exists():
            print(f"{name}: already present ({target.stat().st_size / 1e6:.1f} MB), skipping")
            continue
        print(f"{name}: downloading from {url}")
        try:
            urllib.request.urlretrieve(url, target, reporthook=report)
        except Exception as exc:
            target.unlink(missing_ok=True)
            print(f"\n  failed: {exc}")
            return 1
        print(f"\r  saved to {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
