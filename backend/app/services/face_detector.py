"""
Face detection using OpenCV's bundled Haar cascade. Returning the largest
face bounding box keeps the CNN focused on the subject and not the
background. If no face is found we still run inference on the full frame and
flag `face_detected=False` so the frontend can warn the user.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_detector = cv2.CascadeClassifier(_CASCADE_PATH)


def detect_largest_face(rgb: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return (x, y, w, h) of the largest detected face, or None."""
    if rgb.size == 0:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = _detector.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60)
    )
    if len(faces) == 0:
        return None
    # heuristic: pick the largest face by area
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    return int(x), int(y), int(w), int(h)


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
