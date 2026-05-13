"""
Face detection — YuNet (OpenCV DNN, C++ backend) with a Haar fallback.

Tier 2 of the C++/DSA perf plan replaces the venerable Haar cascade with
YuNet (cv2.FaceDetectorYN_create). YuNet is small (~340 KB ONNX), runs on
OpenCV's optimised C++ DNN backend, is roughly 3x faster end-to-end on
typical 640x480 frames, and is far more accurate on bearded / off-angle /
partially-occluded faces — the failure mode that produced the spurious
"angry 53%" reading on bearded subjects in earlier deployments.

The ONNX weights are not committed to the repo (they live in opencv_zoo
behind Git LFS). The DO build_command runs scripts/download_yunet.py
which writes them to app/services/models/face_detection_yunet_2023mar.onnx.
If the file is missing at runtime (e.g. local dev without the script),
we fall back to the Haar cascade so nothing breaks.

The public API — detect_largest_face(rgb) and crop_face(rgb, box) — is
unchanged: callers don't need to know which backend ran.
"""
from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Optional, Tuple

import cv2
import numpy as np
from loguru import logger

_YUNET_PATH = (
    Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
)

# YuNet expects a fixed input_size hint, but it handles arbitrary frames
# at inference time via setInputSize(). We start with a sensible default
# and reset per-frame.
_DEFAULT_INPUT_SIZE = (320, 320)

# tuned via opencv_zoo defaults; tweakable later if false-positive rate is high
_SCORE_THRESHOLD = 0.6
_NMS_THRESHOLD = 0.3
_TOP_K = 50

_yunet: Optional["cv2.FaceDetectorYN"] = None
_yunet_lock = Lock()
_yunet_size: Tuple[int, int] = _DEFAULT_INPUT_SIZE

_HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_haar = cv2.CascadeClassifier(_HAAR_PATH)


def _get_yunet() -> Optional["cv2.FaceDetectorYN"]:
    """Lazily construct and cache the YuNet detector. Returns None if the
    ONNX file is missing or OpenCV can't load it — caller falls back to
    Haar in that case."""
    global _yunet
    if _yunet is not None:
        return _yunet
    if not _YUNET_PATH.exists():
        return None
    with _yunet_lock:
        if _yunet is not None:
            return _yunet
        try:
            _yunet = cv2.FaceDetectorYN_create(
                str(_YUNET_PATH),
                "",
                _DEFAULT_INPUT_SIZE,
                _SCORE_THRESHOLD,
                _NMS_THRESHOLD,
                _TOP_K,
            )
            logger.info("face_detector: YuNet backend loaded ({})", _YUNET_PATH.name)
        except Exception as exc:
            logger.warning("face_detector: YuNet load failed ({}); falling back to Haar", exc)
            _yunet = None
    return _yunet


def _detect_yunet(rgb: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    det = _get_yunet()
    if det is None:
        return None
    h, w = rgb.shape[:2]
    global _yunet_size
    if (w, h) != _yunet_size:
        det.setInputSize((w, h))
        _yunet_size = (w, h)
    # YuNet expects BGR; our frames come in RGB.
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    n, faces = det.detect(bgr)
    if faces is None or len(faces) == 0:
        return None
    # rows: [x, y, w, h, lmk0_x, lmk0_y, ..., lmk4_y, score]
    # pick the largest face by area to match the previous Haar behaviour.
    best = max(faces, key=lambda r: float(r[2]) * float(r[3]))
    x, y, ww, hh = best[0], best[1], best[2], best[3]
    # clip to image bounds; YuNet occasionally returns slightly out-of-frame
    # boxes near image edges.
    x = max(0, int(round(x)))
    y = max(0, int(round(y)))
    ww = max(1, int(round(ww)))
    hh = max(1, int(round(hh)))
    if x >= w or y >= h:
        return None
    ww = min(ww, w - x)
    hh = min(hh, h - y)
    return x, y, ww, hh


def _detect_haar(rgb: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = _haar.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60)
    )
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    return int(x), int(y), int(w), int(h)


def detect_largest_face(rgb: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return (x, y, w, h) of the largest detected face, or None.

    Tries YuNet first (C++ DNN, faster + more accurate). Falls back to the
    Haar cascade if the YuNet model file is missing or OpenCV's YuNet path
    raises. The fallback path matches the previous detector's behaviour
    exactly so existing callers and tests keep working.
    """
    if rgb.size == 0:
        return None
    box = _detect_yunet(rgb)
    if box is not None:
        return box
    return _detect_haar(rgb)


def crop_face(rgb: np.ndarray, box: Tuple[int, int, int, int], pad: float = 0.15) -> np.ndarray:
    """Crop with a small margin so we don't clip foreheads/chins."""
    h_img, w_img = rgb.shape[:2]
    x, y, w, h = box
    dx, dy = int(w * pad), int(h * pad)
    x0 = max(0, x - dx)
    y0 = max(0, y - dy)
    x1 = min(w_img, x + w + dx)
    y1 = min(h_img, y + h + dy)
    return rgb[y0:y1, x0:x1]
