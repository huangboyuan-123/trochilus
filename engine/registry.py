"""
Trochilus — Person Registry
Manages the lifecycle of modeled persons: creation, state tracking,
and caching coordination with the data repository.
"""
from __future__ import annotations
import logging
from pathlib import Path

import numpy as np

from config.settings import MODELS_DIR
from data.repository import Repository

logger = logging.getLogger(__name__)


class PersonManager:
    """
    Manages person entities and their modeling state.

    Coordinates between the Repository (persistence) and the
    Pipeline (processing).
    """

    def __init__(self, repository: Repository, models_dir: Path = MODELS_DIR):
        self._repo = repository
        self._models_dir = Path(models_dir)
        self._models_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Person Lifecycle
    # ------------------------------------------------------------------

    def create(self, name: str) -> str:
        """Register a new person. Returns person_id."""
        return self._repo.create_person(name)

    def delete(self, person_id: str) -> None:
        """Remove a person and all associated data."""
        person = self._repo.get_person(person_id)
        if person and person.get("model_path"):
            # Clean up model file
            model_path = Path(person["model_path"])
            if model_path.exists():
                model_path.unlink()
        self._repo.delete_person(person_id)

    def list_all(self) -> list[dict]:
        """List all registered persons."""
        return self._repo.list_persons()

    def get(self, person_id: str) -> dict | None:
        """Get person details by ID."""
        return self._repo.get_person(person_id)

    # ------------------------------------------------------------------
    # State Management
    # ------------------------------------------------------------------

    def set_modeling(self, person_id: str, source_count: int) -> None:
        """Mark person as currently in training."""
        self._repo.update_person_state(
            person_id,
            state="modeling",
            source_count=source_count,
        )

    def set_ready(
        self,
        person_id: str,
        model_path: str | Path,
        metrics: dict,
        accepted_count: int,
    ) -> None:
        """Mark person as ready after successful training."""
        self._repo.update_person_state(
            person_id,
            state="ready",
            model_path=str(model_path),
            model_metrics=metrics,
            accepted_count=accepted_count,
        )

    def set_error(self, person_id: str, error_message: str) -> None:
        """Mark person as errored."""
        self._repo.update_person_state(
            person_id,
            state="error",
            error_message=error_message,
        )

    # ------------------------------------------------------------------
    # Feature Caching
    # ------------------------------------------------------------------

    def save_features(
        self,
        person_id: str,
        features: list[tuple[str, np.ndarray, float]],
    ) -> None:
        """Save source face embeddings and quality scores."""
        self._repo.save_person_features(person_id, features)

    def save_reference(self, person_id: str, embedding: np.ndarray) -> None:
        """Cache the fused reference embedding for fast mode."""
        self._repo.save_reference_embedding(person_id, embedding)

    def get_reference(self, person_id: str) -> np.ndarray | None:
        """Get cached reference embedding."""
        return self._repo.get_reference_embedding(person_id)

    # ------------------------------------------------------------------
    # Model Path
    # ------------------------------------------------------------------

    def get_model_path(self, person_id: str) -> Path:
        """Get the expected model checkpoint path for a person."""
        return self._models_dir / f"{person_id}_head.pt"
