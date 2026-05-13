"""
Build-time downloader for the YuNet face-detection ONNX model.

Why this script exists:
  Tier 2 of the perf/quality plan replaces the OpenCV Haar cascade with
  YuNet (cv2.FaceDetectorYN_create). YuNet is ~3x faster on CPU, far more
  accurate on bearded / off-angle / partially occluded faces, and uses
  OpenCV's optimised C++ DNN backend under the hood.

  The ONNX weights (~340 KB) live in the opencv/opencv_zoo repo behind Git
  LFS, so we don't vendor them into our repo. Instead, the DO App Platform
  build environment downloads them once at build time and writes them to
  backend/app/services/models/face_detection_yunet_2023mar.onnx.

  At runtime, face_detector.py loads the file if present and falls back to
  the Haar cascade if it isn't (so local dev without the model still works).

Run from the backend/ directory:
    python scripts/download_yunet.py
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen

# canonical opencv_zoo location for the March 2023 release
PRIMARY_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
# mirror — same blob via the LFS media host (used if PRIMARY redirects)
MEDIA_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
EXPECTED_SHA256 = (
    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
)
EXPECTED_SIZE = 232589  # bytes

OUT_DIR = Path(__file__).resolve().parent.parent / "app" / "services" / "models"
OUT_PATH = OUT_DIR / "face_detection_yunet_2023mar.onnx"


def _fetch(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": "agileworld-build/1.0"})
    with urlopen(req, timeout=30) as r:
        return r.read()


def main() -> int:
    if OUT_PATH.exists() and OUT_PATH.stat().st_size == EXPECTED_SIZE:
        digest = hashlib.sha256(OUT_PATH.read_bytes()).hexdigest()
        if digest == EXPECTED_SHA256:
            print(f"[yunet] already present at {OUT_PATH} (sha256 ok)")
            return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    last_err: Exception | None = None
    for url in (PRIMARY_URL, MEDIA_URL):
        try:
            print(f"[yunet] fetching {url}")
            blob = _fetch(url)
        except Exception as exc:  # network error, 403, etc.
            print(f"[yunet] failed {url}: {exc}", file=sys.stderr)
            last_err = exc
            continue
        if len(blob) < 10000:
            # likely an LFS pointer file rather than the actual binary
            print(
                f"[yunet] {url} returned only {len(blob)} bytes (LFS pointer?), "
                "trying next mirror",
                file=sys.stderr,
            )
            continue
        digest = hashlib.sha256(blob).hexdigest()
        if digest != EXPECTED_SHA256:
            print(
                f"[yunet] sha256 mismatch from {url}: got {digest}, "
                f"expected {EXPECTED_SHA256}",
                file=sys.stderr,
            )
            continue
        OUT_PATH.write_bytes(blob)
        print(f"[yunet] wrote {OUT_PATH} ({len(blob)} bytes, sha256 ok)")
        return 0

    # don't fail the build — face_detector.py will gracefully fall back to
    # the Haar cascade and log a one-time warning. better to deploy with a
    # degraded detector than to fail the whole release.
    msg = f"[yunet] all sources failed (last error: {last_err}). "
    msg += "face_detector.py will fall back to the Haar cascade at runtime."
    print(msg, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
