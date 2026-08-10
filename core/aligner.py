"""
Trochilus — Face Alignment
Landmark-based similarity transform to canonical position.
"""
from __future__ import annotations
import logging

import cv2
import numpy as np

from config.settings import FACE_TARGET_SIZE

logger = logging.getLogger(__name__)

# Facial landmark reference positions for aligned faces.
# Scaled to FACE_TARGET_SIZE (default 160x160 for InceptionResnetV1).
# Original ArcFace references are for 112x112; these are scaled.
# Order: left-eye, right-eye, nose, left-mouth, right-mouth
_ARCFACE_REFERENCE_LANDMARKS = np.array(
    [
        [54.7066, 73.8519],   # left eye
        [105.0454, 73.5734],  # right eye
        [80.0360, 102.4809],  # nose
        [59.3561, 131.9507],  # left mouth
        [101.0427, 131.7201], # right mouth
    ],
    dtype=np.float32,
)


class FaceAligner:
    """
    Aligns face images to a canonical position using similarity transform
    computed from 5-point facial landmarks (MTCNN output format).
    """

    def __init__(self, target_size: tuple[int, int] = FACE_TARGET_SIZE):
        """
        Args:
            target_size: Output aligned face size (w, h). Default from settings (160, 160).
        """
        self._target_size = target_size
        self._ref_landmarks = _ARCFACE_REFERENCE_LANDMARKS.copy()

    def align(
        self, image_bgr: np.ndarray, landmarks: np.ndarray
    ) -> np.ndarray | None:
        """
        Align a face using 5-point landmarks and similarity transform.

        Args:
            image_bgr: Source BGR image (H, W, 3).
            landmarks: (5, 2) facial landmarks. Order must match MTCNN:
                       [left-eye, right-eye, nose, left-mouth, right-mouth].

        Returns:
            Aligned face crop of shape (target_h, target_w, 3) in BGR,
            or None if alignment fails.
        """
        if landmarks is None or landmarks.shape != (5, 2):
            logger.warning("Invalid landmarks shape: %s", landmarks.shape if landmarks is not None else None)
            return None

        try:
            # Compute similarity transform from source landmarks to reference
            M, _ = cv2.estimateAffinePartial2D(
                landmarks.astype(np.float32),
                self._ref_landmarks,
                method=cv2.RANSAC,
                ransacReprojThreshold=2.0,
            )

            if M is None:
                logger.warning("Similarity transform estimation failed.")
                return None

            # Apply transform + crop
            aligned = cv2.warpAffine(
                image_bgr,
                M,
                self._target_size,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            return aligned

        except Exception as exc:
            logger.warning("Face alignment error: %s", exc)
            return None

    def align_batch(
        self, image_bgr: np.ndarray, detections: list
    ) -> list[np.ndarray]:
        """
        Align all detected faces in an image.

        Args:
            image_bgr: Source BGR image.
            detections: List of Detection objects with .landmarks attribute.

        Returns:
            List of aligned face crops (may be shorter than input if some fail).
        """
        aligned = []
        for det in detections:
            if det.landmarks is not None:
                face = self.align(image_bgr, det.landmarks)
                if face is not None:
                    aligned.append(face)
        return aligned
