"""
Trochilus — Scan Worker (QThread)
Runs the batch folder scanning pipeline in the background,
streaming per-image results via signals.
"""
import logging

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)


class ScanWorker(QThread):
    """
    Background worker for batch folder scanning.

    Signals:
        progress(int, int, int) — current, total, matched_count.
        image_result(str, bool, float, str) — path, is_matched, confidence, marked_path.
        finished(str, dict) — session_id and summary dict.
        error(str) — error message.
    """

    progress = Signal(int, int, int)
    image_result = Signal(str, bool, float, str)
    finished = Signal(str, dict)
    error = Signal(str)

    def __init__(self, pipeline, person_id: str, folder_path: str, mode: str = "precise"):
        super().__init__()
        self._pipeline = pipeline
        self._person_id = person_id
        self._folder_path = folder_path
        self._mode = mode
        self._is_cancelled = False

    def run(self) -> None:
        """Execute the scan pipeline in this thread."""
        try:
            def progress_cb(current: int, total: int, matched: int):
                self.progress.emit(current, total, matched)

            def image_cb(path: str, is_matched: bool, confidence: float, marked_path: str):
                self.image_result.emit(path, is_matched, confidence, marked_path)

            def cancel_cb() -> bool:
                return self._is_cancelled

            session_id = self._pipeline.scan_folder(
                folder_path=self._folder_path,
                person_id=self._person_id,
                mode=self._mode,
                progress_callback=progress_cb,
                image_callback=image_cb,
                cancel_check=cancel_cb,
            )

            # Get summary
            summary = self._pipeline._repo.get_scan_summary(session_id) or {}
            self.finished.emit(session_id, summary)

        except Exception as exc:
            logger.exception("Scan worker failed")
            self.error.emit(str(exc))

    def cancel(self) -> None:
        """Request cancellation."""
        self._is_cancelled = True
