"""
Trochilus — Image I/O Utilities
"""
from __future__ import annotations
import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def load_image(path: str | Path, max_dim: int | None = None) -> np.ndarray | None:
    """
    Load an image from disk as BGR numpy array.

    Args:
        path: Image file path.
        max_dim: If set, resize so the long edge ≤ max_dim (keeps aspect ratio).

    Returns:
        BGR image array (H, W, 3), or None if loading fails.
    """
    path = Path(path)
    if not path.exists():
        logger.warning("Image not found: %s", path)
        return None

    try:
        # Use imdecode for better Unicode path support on Windows
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)

        if img is None:
            logger.warning("Failed to decode image: %s", path)
            return None

        if max_dim is not None:
            h, w = img.shape[:2]
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                new_w, new_h = int(w * scale), int(h * scale)
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        return img

    except Exception as exc:
        logger.warning("Error loading image %s: %s", path, exc)
        return None


def save_image(path: str | Path, image_bgr: np.ndarray) -> bool:
    """
    Save a BGR image to disk (Unicode-safe).

    Uses imencode + file write instead of imwrite, because
    cv2.imwrite does NOT support Unicode paths on Windows.

    Args:
        path: Output file path (supports Chinese/Unicode).
        image_bgr: BGR image array.

    Returns:
        True on success, False on failure.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        ext = path.suffix  # e.g. '.png', '.jpg'
        success, buf = cv2.imencode(ext, image_bgr)
        if not success:
            logger.warning("cv2.imencode failed for: %s", path)
            return False
        with open(path, "wb") as f:
            f.write(buf.tobytes())
        return True
    except Exception as exc:
        logger.warning("Error saving image %s: %s", path, exc)
        return False


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR to RGB."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image_rgb: np.ndarray) -> np.ndarray:
    """Convert RGB to BGR."""
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)


def resize_image(
    image_bgr: np.ndarray, max_dim: int
) -> np.ndarray:
    """Resize image so long edge ≤ max_dim, preserving aspect ratio."""
    h, w = image_bgr.shape[:2]
    if max(h, w) <= max_dim:
        return image_bgr
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
