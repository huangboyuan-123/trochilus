"""
Trochilus — Application Entry Point
小样本高精度人脸标记检索软件

Launches the PySide6 desktop application, initializes all models,
and wires the processing pipeline to the UI.
"""
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

# ------------------------------------------------------------------
# Bootstrap: add project root to path
# ------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def main() -> None:
    """Application entry point."""

    # --- Qt Application ---
    app = QApplication(sys.argv)
    app.setApplicationName("Trochilus")
    app.setOrganizationName("Trochilus")

    # High-DPI is automatic in Qt6 — no explicit attributes needed

    # Load dark theme stylesheet
    _load_stylesheet(app)

    # --- Logging ---
    from config.logging_config import setup_logging
    logger = setup_logging("trochilus", log_to_file=True)

    # --- System Info ---
    from utils.system_info import log_system_info, limit_gpu_memory
    log_system_info()

    # Limit GPU memory
    try:
        from config.settings import CUDA_MEMORY_FRACTION
        limit_gpu_memory(CUDA_MEMORY_FRACTION)
    except Exception:
        pass

    # --- Initialize Pipeline ---
    logger.info("Initializing Trochilus pipeline...")

    try:
        from models.backbone import ArcFaceBackbone
        from core.detector import FaceDetector
        from core.aligner import FaceAligner
        from core.quality import QualityFilter
        from core.augmentor import FaceAugmentor
        from data.repository import Repository
        from engine.pipeline import Pipeline

        # Create components
        backbone = ArcFaceBackbone()
        detector = FaceDetector()
        aligner = FaceAligner()
        quality = QualityFilter()
        augmentor = FaceAugmentor()
        repository = Repository()

        # Build pipeline (InceptionResnetV1 — always available)
        pipeline = Pipeline(
            backbone=backbone,
            detector=detector,
            aligner=aligner,
            quality=quality,
            augmentor=augmentor,
            repository=repository,
        )
        pipeline.initialize()

    except FileNotFoundError as exc:
        logger.error("Model file not found: %s", exc)
        QMessageBox.critical(
            None,
            "Model Not Found",
            str(exc),
        )
        sys.exit(1)

    except Exception as exc:
        logger.error("Failed to initialize pipeline: %s", exc)
        traceback.print_exc()
        QMessageBox.critical(
            None,
            "Initialization Error",
            f"Failed to initialize the application:\n\n{exc}\n\n"
            "Please ensure all dependencies are installed:\n"
            "  pip install -r requirements.txt",
        )
        sys.exit(1)

    # --- Build UI ---
    logger.info("Starting UI...")
    from ui.main_window import MainWindow

    window = MainWindow(pipeline=pipeline)
    window.set_pipeline(pipeline)

    # Load existing persons into the UI
    try:
        persons = repository.list_persons()
        window._person_panel.refresh_list(persons)
    except Exception:
        pass

    window.show()

    # --- Run ---
    exit_code = app.exec()

    # Cleanup
    pipeline.shutdown()
    sys.exit(exit_code)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _load_stylesheet(app: QApplication) -> None:
    """Load and apply the dark theme QSS stylesheet."""
    from config.settings import BASE_DIR
    qss_path = BASE_DIR / "ui" / "resources" / "styles.qss"
    if qss_path.exists():
        qss = qss_path.read_text(encoding="utf-8")
        app.setStyleSheet(qss)


# ------------------------------------------------------------------
# Entry Point
# ------------------------------------------------------------------

if __name__ == "__main__":
    main()
