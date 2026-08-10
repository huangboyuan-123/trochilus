"""
Trochilus — Main Application Window
Top-level PySide6 window composing all widget panels.
"""
from __future__ import annotations
import logging
from pathlib import Path

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QAction, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenuBar,
    QMessageBox,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from config.settings import WINDOW_TITLE, WINDOW_WIDTH, WINDOW_HEIGHT
from ui.widgets.person_panel import PersonPanel
from ui.widgets.scan_panel import ScanPanel
from ui.widgets.results_panel import ResultsPanel
from ui.widgets.target_person_bar import TargetPersonBar

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """
    Trochilus main application window.

    Layout:
        ┌──────────────────────────────────────────┐
        │  Menu Bar                                 │
        ├────────────┬─────────────────────────────┤
        │ Person     │  Scan Panel                  │
        │ Panel      │                              │
        │ (Left)     │  Results Panel               │
        │            │  (Right)                     │
        ├────────────┴─────────────────────────────┤
        │  Status Bar                               │
        └──────────────────────────────────────────┘
    """

    def __init__(self, pipeline=None):
        super().__init__()
        self._pipeline = pipeline
        self._current_person_id: str | None = None
        self._setup_ui()
        self._connect_signals()

    # ------------------------------------------------------------------
    # UI Setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the window layout."""
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(WINDOW_WIDTH, WINDOW_HEIGHT)
        self.setMinimumSize(900, 600)

        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # Splitter: left (person panel) | right (scan + results)
        splitter = QSplitter(Qt.Horizontal)

        # Left panel — Person management
        self._person_panel = PersonPanel()
        splitter.addWidget(self._person_panel)

        # Right panel — Scan + Results stacked vertically
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        self._scan_panel = ScanPanel()
        self._target_bar = TargetPersonBar()
        self._results_panel = ResultsPanel()

        right_layout.addWidget(self._scan_panel, 1)
        right_layout.addWidget(self._target_bar, 0)   # fixed height, no stretch
        right_layout.addWidget(self._results_panel, 5)

        splitter.addWidget(right_widget)
        splitter.setSizes([280, 700])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        main_layout.addWidget(splitter)

        # Menu bar
        self._setup_menu()

        # Status bar
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_label = QLabel("Ready")
        self._status_bar.addWidget(self._status_label)

    def _setup_menu(self) -> None:
        """Create menu bar entries."""
        menu = self.menuBar()

        # File menu
        file_menu = menu.addMenu("&File")
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        # Settings menu
        settings_menu = menu.addMenu("&Settings")
        settings_action = QAction("&Preferences...", self)
        settings_action.triggered.connect(self._open_settings)
        settings_menu.addAction(settings_action)

        # Help menu
        help_menu = menu.addMenu("&Help")
        about_action = QAction("&About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    # ------------------------------------------------------------------
    # Signal Wiring
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        """Connect widget signals to slots."""
        self._person_panel.person_selected.connect(self._on_person_selected)
        self._person_panel.training_requested.connect(self._on_training_requested)
        self._scan_panel.scan_requested.connect(self._on_scan_requested)
        # Route scan results into the gallery
        self._scan_panel.scan_image_result.connect(self._results_panel.add_result)
        self._scan_panel.scan_finished.connect(self._on_scan_finished)
        self._results_panel.view_image_requested.connect(self._on_view_image)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_person_selected(self, person_id: str) -> None:
        """Handle person selection from the person panel."""
        self._current_person_id = person_id
        self._scan_panel.set_person(person_id)
        self._status_label.setText(f"Selected: {person_id[:8]}...")
        self._update_target_bar(person_id)

    def _on_training_requested(self, person_name: str, image_paths: list[str]) -> None:
        """Handle training request from person panel."""
        if self._pipeline is None:
            QMessageBox.warning(self, "Error", "Pipeline not initialized.")
            return

        # Delegate to the person panel's training worker
        self._person_panel.start_training(self._pipeline, person_name, image_paths)

    def _on_scan_requested(self, folder_path: str, mode: str) -> None:
        """Handle scan request from scan panel."""
        if self._pipeline is None:
            QMessageBox.warning(self, "Error", "Pipeline not initialized.")
            return
        if self._current_person_id is None:
            QMessageBox.warning(self, "Warning", "Please select or create a person first.")
            return

        # Clear previous results, set cache dir for marked images
        self._results_panel.clear()
        from pathlib import Path
        cache_dir = Path(folder_path) / "_trochilus_cache"
        self._results_panel.set_output_dir(str(cache_dir))

        self._scan_panel.start_scan(
            self._pipeline, self._current_person_id, folder_path, mode
        )

    def _on_scan_finished(self, session_id: str, summary: dict) -> None:
        """Scan complete — status bar update."""
        matched = summary.get("matched_count", 0)
        total = summary.get("total", 0)
        self._status_label.setText(f"Scan done: {matched}/{total} matched")

    def _update_target_bar(self, person_id: str) -> None:
        """Load person data from DB and show in the target bar."""
        if self._pipeline is None:
            return
        try:
            person = self._pipeline._repo.get_person(person_id)
            if person:
                # Get source image paths from person_features
                # The features table stores source_image paths
                import sqlite3
                conn = self._pipeline._repo._conn
                rows = conn.execute(
                    "SELECT DISTINCT source_image FROM person_features WHERE person_id = ?",
                    (person_id,)
                ).fetchall()
                # source_image format: "path#faceN", extract the path
                source_paths = []
                seen = set()
                for r in rows:
                    path = r["source_image"].rsplit("#", 1)[0]
                    if path not in seen:
                        seen.add(path)
                        source_paths.append(path)
                self._target_bar.set_person(person, source_paths)
            else:
                self._target_bar.set_person(None)
        except Exception:
            self._target_bar.set_person(None)

    def _on_view_image(self, image_path: str) -> None:
        """Open a full-size image viewer."""
        from ui.widgets.image_viewer import ImageViewer
        viewer = ImageViewer()
        viewer.load_image(image_path)
        viewer.show()
        # Keep reference to prevent GC
        if not hasattr(self, '_viewers'):
            self._viewers = []
        self._viewers.append(viewer)

    def _open_settings(self) -> None:
        """Open the settings dialog."""
        from ui.widgets.settings_dialog import SettingsDialog
        dialog = SettingsDialog(self)
        dialog.exec()

    def _show_about(self) -> None:
        """Show the About dialog."""
        QMessageBox.about(
            self,
            "About Trochilus",
            "<h3>Trochilus</h3>"
            "<p>小样本高精度人脸标记检索软件</p>"
            "<p>Version 1.0.0</p>"
            "<p>基于小样本学习（Few-Shot Learning）的本地离线人脸识别工具。<br>"
            "仅需 2~3 张样本照片即可完成专属人物建模。</p>"
            "<p>全程本地运行，保护您的隐私安全。</p>",
        )

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def set_pipeline(self, pipeline) -> None:
        """Set the processing pipeline reference."""
        self._pipeline = pipeline

    def set_status(self, message: str) -> None:
        """Update the status bar message."""
        self._status_label.setText(message)
