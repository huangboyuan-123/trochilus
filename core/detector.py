"""
Trochilus — Face Detector (MTCNN)
Wraps facenet-pytorch's MTCNN implementation for face detection
and landmark extraction.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass

import numpy as np
import torch

from config.settings import (
    MTCNN_MIN_FACE_SIZE,
    MTCNN_THRESHOLDS,
    MTCNN_DEVICE,
    IMAGE_MAX_DIM,
)

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Single face detection result."""

    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float  # Detection confidence [0, 1]
    landmarks: np.ndarray | None  # (5, 2) facial landmarks or None
    # Landmark order: left-eye, right-eye, nose, left-mouth, right-mouth


class FaceDetector:
    """
    Face detector using MTCNN via facenet-pytorch.

    Usage:
        detector = FaceDetector()
        detector.initialize()
        detections = detector.detect(bgr_image)
        faces, dets = detector.detect_and_extract(bgr_image)
    """

    def __init__(
        self,
        min_face_size: int = MTCNN_MIN_FACE_SIZE,
        thresholds: tuple[float, float, float] = MTCNN_THRESHOLDS,
        device: str = MTCNN_DEVICE,
        max_image_dim: int = IMAGE_MAX_DIM,
    ):
        self._min_face_size = min_face_size
        self._thresholds = thresholds
        self._max_image_dim = max_image_dim
        self._device = self._resolve_device(device)
        self._mtcnn = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Load the MTCNN model. Call once before detection."""
        from facenet_pytorch import MTCNN as MTCNNModel

        self._mtcnn = MTCNNModel(
            image_size=self._max_image_dim,
            margin=0,
            min_face_size=self._min_face_size,
            thresholds=self._thresholds,
            factor=0.709,
            post_process=False,
            keep_all=True,
            device=self._device,
        )
        logger.info(
            "MTCNN detector initialized (device=%s, min_face=%dpx)",
            self._device,
            self._min_face_size,
        )

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        """
        Detect all faces in a BGR image.

        Args:
            image_bgr: (H, W, 3) BGR image array.

        Returns:
            List of Detection objects, one per detected face.
        """
        if self._mtcnn is None:
            raise RuntimeError("Detector not initialized. Call .initialize() first.")

        return self._detect_mtcnn(image_bgr)

    def detect_and_extract(
        self, image_bgr: np.ndarray, target_size: tuple[int, int] = (160, 160)
    ) -> list[tuple[np.ndarray, Detection]]:
        """
        Detect faces and return resized face crops.

        Args:
            image_bgr: (H, W, 3) BGR image.
            target_size: Output crop size (w, h).

        Returns:
            List of (face_crop_bgr, Detection) tuples.
        """
        detections = self.detect(image_bgr)
        results = []

        for det in detections:
            x, y, w, h = det.bbox
            h_img, w_img = image_bgr.shape[:2]
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w_img, x + w)
            y2 = min(h_img, y + h)

            if x2 <= x1 or y2 <= y1:
                continue

            face_crop = image_bgr[y1:y2, x1:x2]
            import cv2
            face_crop = cv2.resize(face_crop, target_size)
            results.append((face_crop, det))

        return results

    @property
    def is_initialized(self) -> bool:
        return self._mtcnn is not None

    # ------------------------------------------------------------------
    # MTCNN Detection
    # ------------------------------------------------------------------

    def _detect_mtcnn(self, image_bgr: np.ndarray) -> list[Detection]:
        """Run MTCNN detection on a single image."""
        import cv2

        h, w = image_bgr.shape[:2]
        scale = 1.0
        if max(h, w) > self._max_image_dim:
            scale = self._max_image_dim / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            image_bgr = cv2.resize(image_bgr, (new_w, new_h))

        # BGR → RGB for facenet-pytorch
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        boxes, probs, landmarks = self._mtcnn.detect(image_rgb, landmarks=True)

        detections = []
        if boxes is not None:
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box
                x1, y1, x2, y2 = (
                    int(x1 / scale), int(y1 / scale),
                    int(x2 / scale), int(y2 / scale),
                )
                w_box, h_box = x2 - x1, y2 - y1
                conf = float(probs[i]) if probs is not None else 0.0
                lms = landmarks[i] if landmarks is not None else None
                if lms is not None:
                    lms = np.array(lms) / scale

                detections.append(Detection(
                    bbox=(x1, y1, w_box, h_box),
                    confidence=conf,
                    landmarks=lms,
                ))

        return detections

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_device(device_spec: str) -> torch.device:
        if device_spec == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_spec)
