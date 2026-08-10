"""
Trochilus — Face Data Augmentation
Generates synthetic training samples from a small set of source faces
to support few-shot learning with only 2-3 reference images.

Uses albumentations for efficient, realistic augmentation.
"""
import logging

import albumentations as A
import cv2
import numpy as np

from config.settings import AUGMENTATION_COUNT

logger = logging.getLogger(__name__)


class FaceAugmentor:
    """
    Produces augmented face variants for few-shot training.

    Transformations:
      - Horizontal flip (p=0.5)
      - Brightness/contrast jitter (±15%)
      - Rotation (±15 degrees)
      - Slight scale variation (±5%)
      - Minor translation (±3%)
    """

    def __init__(self, num_augmented: int = AUGMENTATION_COUNT):
        """
        Args:
            num_augmented: Number of variants to generate per source image.
        """
        self._num_augmented = num_augmented
        self._pipeline = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=0.15, contrast_limit=0.15, p=0.8
                ),
                A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.7),
                A.Affine(
                    scale=(0.95, 1.05),
                    translate_percent={"x": (-0.03, 0.03), "y": (-0.03, 0.03)},
                    p=0.5,
                ),
            ]
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def augment(self, face_image: np.ndarray) -> list[np.ndarray]:
        """
        Generate N augmented variants from one source face.

        Args:
            face_image: (H, W, 3) BGR face crop (112x112 recommended).

        Returns:
            List of N augmented face images in BGR format.
        """
        if face_image is None or face_image.size == 0:
            return []

        # albumentations expects RGB
        face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)

        variants = []
        for _ in range(self._num_augmented):
            augmented = self._pipeline(image=face_rgb)["image"]
            variants.append(cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))

        return variants

    def augment_batch(
        self, face_images: list[np.ndarray]
    ) -> list[np.ndarray]:
        """
        Augment a batch of source faces.

        Args:
            face_images: List of source face crops.

        Returns:
            Flat list of all augmented variants.
        """
        all_variants = []
        for face in face_images:
            variants = self.augment(face)
            all_variants.extend(variants)

        logger.debug(
            "Augmented %d faces → %d variants (×%d)",
            len(face_images),
            len(all_variants),
            self._num_augmented,
        )
        return all_variants
