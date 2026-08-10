"""
Trochilus — Face Marker
Draws bounding boxes and confidence labels on matched faces using OpenCV.
"""
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Visual constants
_MATCH_COLOR = (0, 0, 255)       # Red (BGR) for matched
_UNMATCHED_COLOR = (128, 128, 128)  # Gray for detected but unmatched
_LINE_THICKNESS = 2
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.5
_FONT_THICKNESS = 1
_LABEL_BG_ALPHA = 0.6


def draw_face_boxes(
    image_bgr: np.ndarray,
    match_results: list,  # list of MatchResult
    draw_unmatched: bool = True,
) -> np.ndarray:
    """
    Draw bounding boxes and confidence labels on an image.

    Args:
        image_bgr: Source BGR image (modified in-place AND returned).
        match_results: List of MatchResult objects.
        draw_unmatched: If True, draw gray boxes on unmatched faces too.

    Returns:
        The annotated BGR image.
    """
    # Work on a copy to avoid modifying the original
    annotated = image_bgr.copy()

    for result in match_results:
        x, y, w, h = result.bbox
        color = _MATCH_COLOR if result.is_match else _UNMATCHED_COLOR

        # Draw bounding box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, _LINE_THICKNESS)

        # Build label text
        if result.is_match:
            score = result.tier2_score or result.tier1_score
            label = f"Match {score:.2f}"
        else:
            if result.mode_used == "rejected":
                label = f"Skip {result.tier1_score:.2f}"
            else:
                label = "?"

        # Draw label background
        _draw_label(annotated, label, x, y - 8, color)

    return annotated


def _draw_label(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    """Draw a semi-transparent text label above the bbox."""
    (tw, th), baseline = cv2.getTextSize(text, _FONT, _FONT_SCALE, _FONT_THICKNESS)
    y = max(y, th + 4)

    # Semi-transparent background
    overlay = img.copy()
    cv2.rectangle(
        overlay,
        (x, y - th - 4),
        (x + tw + 4, y + baseline),
        color,
        -1,
    )
    cv2.addWeighted(overlay, _LABEL_BG_ALPHA, img, 1 - _LABEL_BG_ALPHA, 0, img)

    # White text
    cv2.putText(
        img, text, (x + 2, y - 2), _FONT, _FONT_SCALE, (255, 255, 255), _FONT_THICKNESS,
    )
