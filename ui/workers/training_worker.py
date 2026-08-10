"""
Trochilus — Training Worker (QThread)
Runs the few-shot person modeling pipeline in the background.
"""
import logging

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)


class TrainingWorker(QThread):
    """
    Background worker for few-shot person modeling.

    Signals:
        progress(int, str) — percent (0-100) and status message.
        finished(str, dict) — person_id and training metrics.
        error(str) — error message.
    """

    progress = Signal(int, str)
    finished = Signal(str, dict)
    error = Signal(str)

    def __init__(self, pipeline, person_name: str, image_paths: list[str]):
        super().__init__()
        self._pipeline = pipeline
        self._person_name = person_name
        self._image_paths = image_paths
        self._is_cancelled = False

    def run(self) -> None:
        """Execute the modeling pipeline in this thread."""
        try:
            def progress_cb(pct: int, msg: str):
                self.progress.emit(pct, msg)

            def stage_cb(stage: str):
                stage_names = {
                    "register": "Registering person...",
                    "detection": "Detecting faces...",
                    "fusion": "Fusing reference embedding...",
                    "augmentation": "Augmenting samples...",
                    "negatives": "Loading negative samples...",
                    "training": "Training few-shot model...",
                    "saving": "Saving model...",
                }
                self.progress.emit(0, stage_names.get(stage, stage))

            def cancel_cb() -> bool:
                return self._is_cancelled

            person_id = self._pipeline.build_person_model(
                person_name=self._person_name,
                image_paths=self._image_paths,
                progress_callback=progress_cb,
                stage_callback=stage_cb,
                cancel_check=cancel_cb,
            )

            # Get the trained metrics from the repository
            person = self._pipeline._repo.get_person(person_id)
            import json
            metrics = json.loads(person.get("model_metrics", "{}")) if person else {}

            self.finished.emit(person_id, metrics)

        except Exception as exc:
            logger.exception("Training worker failed")
            self.error.emit(str(exc))

    def cancel(self) -> None:
        """Request cancellation."""
        self._is_cancelled = True
