"""
Trochilus — Face Quality Assessment
Filters out low-quality faces before they enter the few-shot pipeline.
Assesses blur, brightness, pose, and size.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass

import cv2
import numpy as np

from config.settings import (
    MIN_BRIGHTNESS,
    MAX_BRIGHTNESS,
    MAX_BLUR_VARIANCE,
    MAX_POSE_ANGLE_DEG,
    MIN_FACE_SIZE_RATIO,
)

logger = logging.getLogger(__name__)


@dataclass
class QualityReport:
    """Quality assessment result for a single face."""

    brightness: float  # Mean pixel intensity [0, 255]
    blur_variance: float  # Laplacian variance (higher = sharper)
    pose_ok: bool  # Approximate pose check
    face_size_ratio: float  # Face area / image area
    passed: bool  # Overall pass/fail
    reject_reasons: list[str]  # Reasons for rejection, if any


class QualityFilter:
    """
    Assesses face crop quality and filters out unsuitable samples.

    Checks performed:
      1. Blur detection via Laplacian variance
      2. Brightness range check
      3. Face size ratio (relative to source image)
      4. Basic pose check via landmark symmetry
    """

    def __init__(
        self,
        min_brightness: float = MIN_BRIGHTNESS,
        max_brightness: float = MAX_BRIGHTNESS,
        max_blur_variance: float = MAX_BLUR_VARIANCE,
        max_pose_angle_deg: float = MAX_POSE_ANGLE_DEG,
        min_face_size_ratio: float = MIN_FACE_SIZE_RATIO,
    ):
        self._min_brightness = min_brightness
        self._max_brightness = max_brightness
        self._max_blur_variance = max_blur_variance
        self._max_pose_angle_deg = max_pose_angle_deg
        self._min_face_size_ratio = min_face_size_ratio

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assess(
        self,
        face_bgr: np.ndarray,
        source_shape: tuple[int, int] | None = None,
        landmarks: np.ndarray | None = None,
    ) -> QualityReport:
        """
        Run all quality checks on a face crop.

        Args:
            face_bgr: Face crop image (H, W, 3) BGR.
            source_shape: (src_h, src_w) of the original image for size check.
            landmarks: (5, 2) facial landmarks for pose check.

        Returns:
            QualityReport with all scores and pass/fail decision.
        """
        reject_reasons = []

        # 1. Brightness
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        if brightness < self._min_brightness:
            reject_reasons.append(f"too_dark({brightness:.0f})")
        elif brightness > self._max_brightness:
            reject_reasons.append(f"too_bright({brightness:.0f})")

        # 2. Blur (Laplacian variance)
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if blur_var < self._max_blur_variance:
            reject_reasons.append(f"too_blurry({blur_var:.0f})")

        # 3. Pose check via landmark symmetry
        pose_ok = self._check_pose(landmarks)

        # 4. Face size ratio
        h_f, w_f = face_bgr.shape[:2]
        face_area = h_f * w_f
        face_size_ratio = 1.0
        if source_shape:
            src_h, src_w = source_shape
            image_area = src_h * src_w
            face_size_ratio = face_area / image_area if image_area > 0 else 0
            if face_size_ratio < self._min_face_size_ratio:
                reject_reasons.append(f"too_small({face_size_ratio:.3f})")

        passed = len(reject_reasons) == 0

        return QualityReport(
            brightness=brightness,
            blur_variance=blur_var,
            pose_ok=pose_ok,
            face_size_ratio=face_size_ratio,
            passed=passed,
            reject_reasons=reject_reasons,
        )

    def filter(
        self,
        face_crops: list[np.ndarray],
        source_shape: tuple[int, int] | None = None,
        landmarks_list: list[np.ndarray | None] | None = None,
    ) -> tuple[list[int], list[QualityReport]]:
        """
        Filter a batch of face crops.

        Args:
            face_crops: List of face images.
            source_shape: (h, w) of the source image for all crops.
            landmarks_list: Per-crop landmark arrays.

        Returns:
            Tuple of (accepted_indices, all_reports).
        """
        reports = []
        accepted = []

        for i, crop in enumerate(face_crops):
            lms = landmarks_list[i] if landmarks_list else None
            report = self.assess(crop, source_shape, lms)
            reports.append(report)
            if report.passed:
                accepted.append(i)

        return accepted, reports

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _check_pose(self, landmarks: np.ndarray | None) -> bool:
        """
        Approximate pose check using facial landmark symmetry.
        Compares eye-level tilt and nose offset from face center.

        Returns True if pose appears acceptable.
        """
        if landmarks is None or landmarks.shape != (5, 2):
            return True  # Can't assess, pass by default

        try:
            # Eye-level tilt
            left_eye = landmarks[0]
            right_eye = landmarks[1]
            dy = right_eye[1] - left_eye[1]
            dx = right_eye[0] - left_eye[0]
            angle = abs(np.degrees(np.arctan2(dy, dx)))

            # Nose horizontal offset
            nose = landmarks[2]
            eye_center_x = (left_eye[0] + right_eye[0]) / 2
            nose_offset = abs(nose[0] - eye_center_x)
            eye_dist = np.linalg.norm(right_eye - left_eye)
            normalized_offset = nose_offset / eye_dist if eye_dist > 0 else 0

            return angle < self._max_pose_angle_deg and normalized_offset < 0.3
        except Exception:
            return True
