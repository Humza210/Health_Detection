"""
Image preprocessing.

Tries to import the C++ pybind11 extension `agile_image` for the heavy
resize/normalisation work; falls back to a pure-NumPy implementation so the
service runs even when the native module isn't built (e.g. in CI).
"""
from __future__ import annotations

import io
import logging
from typing import Tuple

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

try:  # pragma: no cover - depends on compiled extension
    from agile_image import resize_and_normalize as _cpp_resize  # type: ignore

    _HAS_CPP = True
    log.info("Using native C++ image preprocessor")
except Exception:  # noqa: BLE001
    _cpp_resize = None
    _HAS_CPP = False
    log.info("Native C++ preprocessor unavailable — using NumPy fallback")


def decode_image(raw: bytes) -> np.ndarray:
    """Decode arbitrary image bytes to an HxWx3 uint8 RGB array."""
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _python_resize_normalize(arr: np.ndarray, size: int) -> np.ndarray:
    """Pure-Python fallback: bilinear resize via PIL + [0,1] normalisation."""
    img = Image.fromarray(arr)
    img = img.resize((size, size), Image.BILINEAR)
    out = np.asarray(img, dtype=np.float32) / 255.0
    return out


def preprocess(raw: bytes, size: int = 224) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Decode → resize → normalize. Returns (batched_tensor, original_HW)."""
    arr = decode_image(raw)
    h, w = arr.shape[:2]
    if _HAS_CPP and _cpp_resize is not None:
        norm = _cpp_resize(arr, size, size)
    else:
        norm = _python_resize_normalize(arr, size)
    return norm[None, ...].astype(np.float32), (h, w)
