"""
Trochilus — Main Processing Pipeline
Top-level orchestrator that wires all core modules into complete
workflows: person modeling and batch folder scanning.
"""
from __future__ import annotations
import logging
import os
from pathlib import Path
from typing import Callable

import numpy as np

from config.settings import (
    SUPPORTED_EXTENSIONS,
    AUGMENTATION_COUNT,
)
from core.fewshot import FewShotTrainer, FewShotInference
from core.matcher import TwoTierMatcher
from core.marker import draw_face_boxes
from data.repository import Repository
from engine.registry import PersonManager
from utils.file_utils import scan_images
from utils.image_io import load_image, save_image
from utils.metrics import fuse_embeddings

logger = logging.getLogger(__name__)


class PipelineError(Exception):
    """Raised when a pipeline operation fails."""


class Pipeline:
    """
    Top-level orchestrator for all processing workflows.

    Usage:
        pipe = Pipeline(backbone, detector, aligner, quality, augmentor, repo)
        pipe.initialize()
        person_id = pipe.build_person_model("Alice",
            ["photo1.jpg", "photo2.jpg", "photo3.jpg"],
            progress_callback=...)
        session_id = pipe.scan_folder("C:/Photos", person_id,
            mode="precise", progress_callback=...)
    """

    def __init__(
        self,
        backbone,       # ArcFaceBackbone
        detector,       # FaceDetector
        aligner,        # FaceAligner
        quality,        # QualityFilter
        augmentor,      # FaceAugmentor
        repository: Repository,
    ):
        self._backbone = backbone
        self._detector = detector
        self._aligner = aligner
        self._quality = quality
        self._augmentor = augmentor
        self._repo = repository
        self._person_mgr = PersonManager(repository)
        self._trainer = FewShotTrainer(backbone, device=str(backbone.device))
        self._fewshot_inference = FewShotInference(backbone, device=str(backbone.device))
        self._initialized = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Load all models, initialize DB, prepare for operations."""
        if self._initialized:
            return
        self._repo.initialize()
        self._backbone.load()
        self._detector.initialize()
        self._initialized = True
        logger.info("Pipeline initialized (device=%s)", self._backbone.device)

    def shutdown(self) -> None:
        """Release resources."""
        self._initialized = False
        self._backbone.unload()
        self._fewshot_inference.unload()
        self._repo.close()
        logger.info("Pipeline shut down.")

    # ------------------------------------------------------------------
    # Person Modeling Workflow
    # ------------------------------------------------------------------

    def build_person_model(
        self,
        person_name: str,
        image_paths: list[str],
        progress_callback: Callable[[int, str], None] | None = None,
        stage_callback: Callable[[str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> str:
        """
        Complete few-shot person modeling pipeline.

        Stages:
          1. Register person in DB
          2. Face detection + alignment
          3. Quality filtering
          4. Feature extraction
          5. Data augmentation
          6. Few-shot model training
          7. Save model + cache features

        Args:
            person_name: Name/alias for the target person.
            image_paths: List of 2-3 source photo paths.
            progress_callback: Called with (percent, message) during training.
            stage_callback: Called with stage name at each stage transition.
            cancel_check: If returns True, abort pipeline.

        Returns:
            person_id on success.

        Raises:
            PipelineError on failure.
        """
        if not self._initialized:
            raise PipelineError("Pipeline not initialized. Call .initialize() first.")

        if len(image_paths) < 2:
            raise PipelineError("At least 2 source images required for few-shot learning.")

        self._report_stage(stage_callback, "register")
        person_id = self._person_mgr.create(person_name)
        self._person_mgr.set_modeling(person_id, len(image_paths))

        try:
            # --- Stage 1: Face detection ---
            self._report_stage(stage_callback, "detection")
            all_aligned = []
            all_features = []  # (source_path, embedding, quality_score)

            for img_path in image_paths:
                if cancel_check and cancel_check():
                    raise PipelineError("Modelling cancelled by user.")

                image = load_image(img_path)
                if image is None:
                    logger.warning("Failed to load image: %s", img_path)
                    continue

                _, embeddings, detections = self._extract(image)
                for j, (emb, det) in enumerate(zip(embeddings, detections)):
                    # Quality check
                    crop = None  # We'll compute on aligned version
                    report = self._quality.assess(
                        image, image.shape[:2], det.landmarks
                    )
                    if report.passed:
                        all_features.append((
                            f"{img_path}#face{j}",
                            emb,
                            1.0 - len(report.reject_reasons) * 0.25,
                        ))

            if len(all_features) < 2:
                raise PipelineError(
                    f"Only {len(all_features)} valid faces found across {len(image_paths)} images. "
                    "Need at least 2 for few-shot learning."
                )

            # --- Stage 2: Fuse reference embedding ---
            self._report_stage(stage_callback, "fusion")
            source_embeddings = [f[1] for f in all_features]
            fused_ref = fuse_embeddings(source_embeddings, method="mean")
            self._person_mgr.save_features(person_id, all_features)
            self._person_mgr.save_reference(person_id, fused_ref)

            # --- Stage 3: Data augmentation ---
            self._report_stage(stage_callback, "augmentation")
            self._report_progress(progress_callback, 10, "Generating augmented samples...")

            # We need face crops for augmentation - detect again for aligned crops
            positive_embeddings = []
            for img_path in image_paths:
                if cancel_check and cancel_check():
                    raise PipelineError("Modelling cancelled by user.")
                image = load_image(img_path)
                if image is None:
                    continue
                face_crops, _, _ = self._extract(image)
                for crop in face_crops:
                    variants = self._augmentor.augment(crop)
                    for variant in variants:
                        emb = self._backbone.extract(variant)
                        positive_embeddings.append(emb)

            # Also include original embeddings
            positive_embeddings.extend(source_embeddings)

            self._report_progress(progress_callback, 20,
                f"Prepared {len(positive_embeddings)} positive samples")

            # --- Stage 4: Negative samples ---
            self._report_stage(stage_callback, "negatives")
            negative_embeddings = self._load_negative_samples()
            self._report_progress(progress_callback, 30,
                f"Loaded {len(negative_embeddings)} negative samples")

            # --- Stage 5: Few-shot training ---
            self._report_stage(stage_callback, "training")

            def training_progress(epoch: int, train_loss: float, val_loss: float):
                pct = 30 + int(60 * epoch / 100)  # 30% → 90%
                self._report_progress(
                    progress_callback, pct,
                    f"Training epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}"
                )

            metrics = self._trainer.train(
                positive_samples=positive_embeddings,
                negative_samples=negative_embeddings,
                progress_callback=training_progress,
                cancel_check=cancel_check,
            )

            # --- Stage 6: Save model ---
            self._report_stage(stage_callback, "saving")
            self._report_progress(progress_callback, 95, "Saving model...")
            model_path = self._person_mgr.get_model_path(person_id)
            self._trainer.save_model(model_path)
            self._person_mgr.set_ready(
                person_id, model_path, metrics, len(all_features)
            )

            self._report_progress(progress_callback, 100, "Model ready!")
            logger.info("Person '%s' model built successfully (id=%s)", person_name, person_id)
            return person_id

        except Exception as exc:
            error_msg = str(exc)
            logger.error("Person modeling failed: %s", error_msg)
            try:
                self._person_mgr.set_error(person_id, error_msg)
            except Exception:
                pass
            raise PipelineError(f"Modeling failed: {error_msg}") from exc

    # ------------------------------------------------------------------
    # Batch Scan Workflow
    # ------------------------------------------------------------------

    def scan_folder(
        self,
        folder_path: str | Path,
        person_id: str,
        output_dir: str | Path | None = None,
        mode: str = "precise",
        progress_callback: Callable[[int, int, int], None] | None = None,
        image_callback: Callable[[str, bool, float, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> str:
        """
        Scan a folder for images containing the target person.

        Args:
            folder_path: Root folder to scan.
            person_id: Target person UUID.
            output_dir: Where to save classified + marked results.
            mode: 'fast' or 'precise'.
            progress_callback: Called with (current, total, matched_count).
            image_callback: Called with (image_path, is_matched, confidence, marked_path).
            cancel_check: If returns True, abort scan.

        Returns:
            session_id for retrieving results.
        """
        if not self._initialized:
            raise PipelineError("Pipeline not initialized. Call .initialize() first.")

        person = self._person_mgr.get(person_id)
        if person is None:
            raise PipelineError(f"Person not found: {person_id}")

        # Load reference embedding for Tier 1
        ref_emb = self._person_mgr.get_reference(person_id)
        if ref_emb is None:
            raise PipelineError(f"No reference embedding for person: {person_id}")

        # Load few-shot model for precise mode
        if mode == "precise" and person.get("model_path"):
            model_path = Path(person["model_path"])
            if model_path.exists():
                self._fewshot_inference.load_model(model_path)

        # Create scan session
        output_dir = Path(output_dir) if output_dir else Path(folder_path) / "_trochilus_output"
        session_id = self._repo.create_scan_session(person_id, folder_path, mode, output_dir)

        # Set up matcher
        matcher = TwoTierMatcher(fewshot_inference=self._fewshot_inference)
        matcher.set_reference(ref_emb)

        # Scan images
        image_paths = scan_images(folder_path, recursive=True)
        total = len(image_paths)
        matched_count = 0
        all_results = []

        self._repo.update_scan_progress(session_id, total_images=total)

        for idx, img_path in enumerate(image_paths):
            if cancel_check and cancel_check():
                self._repo.update_scan_progress(session_id, status="cancelled")
                break

            try:
                img_path_str = str(img_path)
                image = load_image(img_path_str)
                if image is None:
                    continue

                face_crops, embeddings, detections = self._extract(image)

                if not embeddings:
                    # No faces found — classify as unmatched
                    result_id = self._repo.save_scan_result(
                        session_id, img_path_str, person_id,
                        face_count=0, match_count=0,
                        is_matched=False, max_confidence=None,
                        marked_path=None,
                    )
                    all_results.append({
                        "image_path": img_path_str,
                        "is_matched": False,
                        "max_confidence": None,
                        "marked_path": None,
                    })
                    if image_callback:
                        image_callback(img_path_str, False, 0.0, "")
                    continue

                # Two-tier matching
                bboxes = [d.bbox for d in detections]
                match_results = matcher.match_faces(
                    embeddings=embeddings,
                    bboxes=bboxes,
                    face_crops=face_crops,
                    mode=mode,
                )

                # Determine image-level result
                matched_faces = [r for r in match_results if r.is_match]
                is_matched = len(matched_faces) > 0
                max_conf = max(
                    (r.tier2_score or r.tier1_score for r in match_results), default=0.0
                )

                # Draw boxes on matched images in memory
                marked_path = None
                if is_matched:
                    marked_image = draw_face_boxes(image, match_results, draw_unmatched=True)
                    # Save to simple cache dir (temp), not a duplicate output folder
                    cache_dir = output_dir / ".cache"
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    marked_path = str(cache_dir / f"marked_{idx:05d}_{img_path.name}")
                    save_image(marked_path, marked_image)
                    matched_count += 1
                else:
                    # Unmatched — show original directly
                    marked_path = None

                # Persist result
                result_id = self._repo.save_scan_result(
                    session_id, img_path_str, person_id,
                    face_count=len(embeddings),
                    match_count=len(matched_faces),
                    is_matched=is_matched,
                    max_confidence=max_conf,
                    marked_path=marked_path,
                )

                # Persist per-face details
                for j, mr in enumerate(match_results):
                    self._repo.save_face_detection(
                        result_id, j, mr.bbox,
                        mr.tier1_score, mr.tier2_score,
                        mr.is_match,
                        quality_score=None,
                    )

                all_results.append({
                    "image_path": img_path_str,
                    "is_matched": is_matched,
                    "max_confidence": max_conf,
                    "marked_path": marked_path,
                })

                if image_callback:
                    image_callback(img_path_str, is_matched, max_conf, marked_path or "")

            except Exception as exc:
                logger.warning("Error processing %s: %s", img_path, exc)
                continue

            # Progress
            if progress_callback:
                progress_callback(idx + 1, total, matched_count)

            # Update session stats periodically
            if (idx + 1) % 10 == 0:
                self._repo.update_scan_progress(
                    session_id,
                    matched_images=matched_count,
                    total_faces=sum(r.face_count for r in self._repo.get_scan_results(session_id) if r),
                )

        # Finish
        self._repo.finish_scan_session(session_id)

        logger.info("Scan complete: %d/%d images matched", matched_count, total)
        return session_id

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _extract(self, image: np.ndarray):
        """Extract faces + embeddings from an image."""
        from core.extractor import FeatureExtractor
        extractor = FeatureExtractor(self._backbone, self._detector, self._aligner)
        return extractor.extract_from_image(image)

    def _load_negative_samples(self) -> list[np.ndarray]:
        """
        Load or generate negative sample embeddings.

        Strategy:
          1. Try loading from built-in negative bank folder
          2. If empty, generate random embeddings as noise negatives
             (works because ArcFace space is well-separated)
        """
        from config.settings import NEGATIVE_BANK_DIR

        neg_dir = Path(NEGATIVE_BANK_DIR)
        embeddings = []

        if neg_dir.exists():
            for ext in SUPPORTED_EXTENSIONS:
                for img_path in neg_dir.glob(f"*{ext}"):
                    image = load_image(str(img_path))
                    if image is None:
                        continue
                    face_crops, _, _ = self._extract(image)
                    for crop in face_crops:
                        emb = self._backbone.extract(crop)
                        embeddings.append(emb)
                        # Augment negatives too
                        variants = self._augmentor.augment(crop)
                        for v in variants:
                            embeddings.append(self._backbone.extract(v))

        if not embeddings:
            # Noise-based fallback negatives (random unit vectors)
            logger.warning(
                "No negative samples found in %s. Using random negatives. "
                "For best results, add face images to the negative bank.",
                neg_dir,
            )
            for _ in range(100):
                vec = np.random.randn(512).astype(np.float32)
                vec /= np.linalg.norm(vec)
                embeddings.append(vec)

        logger.info("Negative sample bank: %d embeddings", len(embeddings))
        return embeddings

    # ------------------------------------------------------------------
    # Progress Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _report_progress(
        callback: Callable | None, pct: int, message: str
    ) -> None:
        if callback:
            callback(pct, message)

    @staticmethod
    def _report_stage(callback: Callable | None, stage: str) -> None:
        if callback:
            callback(stage)
