"""
Trochilus — Feature Extractor
High-level interface combining face detection, alignment, and
ArcFace feature extraction into a single pipeline.
"""
import logging

import numpy as np

from config.settings import (
    FACE_TARGET_SIZE,
    BATCH_SIZE,
)

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Unified feature extraction pipeline.

    Detects faces in an image, aligns them, and extracts 512-d
    ArcFace embeddings. Designed to be used as a stateless component
    within the engine layer.
    """

    def __init__(self, backbone, detector, aligner):
        """
        Args:
            backbone: ArcFaceBackbone instance.
            detector: FaceDetector instance.
            aligner: FaceAligner instance.
        """
        self._backbone = backbone
        self._detector = detector
        self._aligner = aligner

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_from_image(
        self, image_bgr: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray], list]:
        """
        Full pipeline on a single image: detect → align → extract.

        Args:
            image_bgr: BGR image array (H, W, 3).

        Returns:
            Tuple of:
              - face_crops: list of aligned face images (112, 112, 3) BGR
              - embeddings: list of (512,) normalized np.ndarray
              - detections: list of Detection objects
        """
        results = self._detector.detect_and_extract(
            image_bgr, target_size=FACE_TARGET_SIZE
        )
        # detect_and_extract returns list of (face_crop, Detection) tuples
        face_crops = [r[0] for r in results]
        detections = [r[1] for r in results]

        # If landmarks are available, do proper alignment
        aligned_crops = []
        valid_detections = []
        for i, det in enumerate(detections):
            if det.landmarks is not None:
                aligned = self._aligner.align(image_bgr, det.landmarks)
                if aligned is not None:
                    aligned_crops.append(aligned)
                    valid_detections.append(det)
                else:
                    # Fallback: use the simple crop
                    aligned_crops.append(face_crops[i])
                    valid_detections.append(det)
            else:
                aligned_crops.append(face_crops[i])
                valid_detections.append(det)

        embeddings = []
        for crop in aligned_crops:
            emb = self._backbone.extract(crop)
            embeddings.append(emb)

        return aligned_crops, embeddings, valid_detections

    def extract_from_crops(
        self, face_crops: list[np.ndarray]
    ) -> np.ndarray:
        """
        Extract embeddings from pre-cropped aligned faces.

        Args:
            face_crops: List of (112, 112, 3) BGR face images.

        Returns:
            (N, 512) array of normalized embeddings.
        """
        return self._backbone.extract_batch(face_crops)

    @property
    def embedding_dim(self) -> int:
        return self._backbone.embedding_dim
