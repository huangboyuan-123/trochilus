"""
Trochilus — Two-Tier Face Matcher
Orchestrates the dual-tier verification strategy:

  Tier 1: Cosine similarity coarse screening using mean reference embedding.
          Fast reject (sim < 0.30) → skip; candidate (0.30 ≤ sim < 0.55) →
          pass to Tier 2; strong (sim ≥ 0.55) → direct match in fast mode.

  Tier 2: Few-shot binary classifier fine judgment (precise mode)
          or second cosine check (fast mode).
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field

import numpy as np

from config.settings import (
    TIER1_THRESHOLD,
    TIER1_FAST_REJECT,
    TIER2_FAST_THRESHOLD,
    TIER2_PRECISE_THRESHOLD,
)
from utils.metrics import cosine_similarity

logger = logging.getLogger(__name__)


@dataclass
class MatchResult:
    """Result of two-tier matching for a single face."""

    face_index: int               # 0-based index within the image
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    tier1_score: float            # Cosine similarity to reference [0, 1]
    tier2_score: float | None     # Few-shot confidence (precise) or 2nd cosine (fast)
    is_match: bool                # Final decision
    mode_used: str                # 'tier1_only', 'tier2_fewshot', 'tier2_cosine', 'rejected'


class TwoTierMatcher:
    """
    Two-tier face verification pipeline.

    Usage:
        matcher = TwoTierMatcher(fewshot_inference=fsi)
        matcher.set_reference(ref_embedding)
        results = matcher.match_faces(face_embeddings, face_bboxes, mode="precise")
    """

    def __init__(self, fewshot_inference=None):
        """
        Args:
            fewshot_inference: FewShotInference instance (optional, for precise mode).
        """
        self._fewshot = fewshot_inference
        self._reference: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_reference(self, reference_embedding: np.ndarray) -> None:
        """Set the target reference embedding for Tier 1 coarse screening."""
        self._reference = reference_embedding.astype(np.float32)

    def match_faces(
        self,
        embeddings: list[np.ndarray],
        bboxes: list[tuple[int, int, int, int]],
        face_crops: list[np.ndarray] | None = None,
        mode: str = "precise",
        tier1_threshold: float = TIER1_THRESHOLD,
        tier1_fast_reject: float = TIER1_FAST_REJECT,
        tier2_precise_threshold: float = TIER2_PRECISE_THRESHOLD,
        tier2_fast_threshold: float = TIER2_FAST_THRESHOLD,
    ) -> list[MatchResult]:
        """
        Run two-tier matching on all faces detected in an image.

        Args:
            embeddings: List of (512,) face embeddings.
            bboxes: List of (x, y, w, h) bounding boxes.
            face_crops: List of aligned face crops (required for precise mode).
            mode: 'fast' or 'precise'.
            tier1_threshold: Min cosine similarity for Tier 1 candidate.
            tier1_fast_reject: Below this cosine → immediate reject.
            tier2_precise_threshold: Min model confidence for Tier 2 precise match.
            tier2_fast_threshold: Min cosine for Tier 2 fast match.

        Returns:
            List of MatchResult, one per face.
        """
        if self._reference is None:
            raise RuntimeError("Reference embedding not set. Call .set_reference() first.")

        results = []

        for i, emb in enumerate(embeddings):
            bbox = bboxes[i] if i < len(bboxes) else (0, 0, 0, 0)

            # --- Tier 1: Cosine similarity coarse screening ---
            t1_score = cosine_similarity(emb, self._reference)

            # Fast reject
            if t1_score < tier1_fast_reject:
                results.append(MatchResult(
                    face_index=i, bbox=bbox,
                    tier1_score=t1_score, tier2_score=None,
                    is_match=False, mode_used="rejected",
                ))
                continue

            # --- Tier 2 ---
            if mode == "fast":
                # Fast mode: second cosine threshold
                is_match = t1_score >= tier2_fast_threshold
                results.append(MatchResult(
                    face_index=i, bbox=bbox,
                    tier1_score=t1_score, tier2_score=t1_score,
                    is_match=is_match,
                    mode_used="tier1_only" if t1_score >= tier2_fast_threshold else "tier2_cosine",
                ))

            elif mode == "precise":
                # Precise mode: few-shot model verification
                if self._fewshot is not None and self._fewshot.is_loaded and face_crops and i < len(face_crops):
                    try:
                        is_match, t2_confidence = self._fewshot.predict(face_crops[i])
                        is_match = is_match and t2_confidence >= tier2_precise_threshold
                        results.append(MatchResult(
                            face_index=i, bbox=bbox,
                            tier1_score=t1_score, tier2_score=t2_confidence,
                            is_match=is_match, mode_used="tier2_fewshot",
                        ))
                    except Exception as exc:
                        logger.warning("Few-shot prediction failed for face %d: %s", i, exc)
                        # Fallback to cosine check
                        is_match = t1_score >= tier2_fast_threshold
                        results.append(MatchResult(
                            face_index=i, bbox=bbox,
                            tier1_score=t1_score, tier2_score=None,
                            is_match=is_match, mode_used="tier2_cosine",
                        ))
                else:
                    # No few-shot model available, fallback to cosine
                    is_match = t1_score >= tier1_threshold
                    results.append(MatchResult(
                        face_index=i, bbox=bbox,
                        tier1_score=t1_score, tier2_score=None,
                        is_match=is_match, mode_used="tier1_only",
                    ))

        return results
