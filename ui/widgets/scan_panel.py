"""
Trochilus — Scan Panel (Right Top)
Folder selection, mode switching, and scan control.
"""
from __future__ import annotations
import logging

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

logger = logging.getLogger(__name__)


class ScanPanel(QWidget):
    """Scan config + progress. Re-emits worker signals for the results panel."""

    scan_requested = Signal(str, str)
    scan_progress = Signal(int, int, int)             # current, total, matched
    scan_image_result = Signal(str, bool, float, str) # path, is_matched, confidence, marked_path
    scan_finished = Signal(str, dict)                  # session_id, summary

    def __init__(self, parent=None):
        super().__init__(parent)
        self._person_id: str | None = None
        self._scan_worker = None
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        group = QGroupBox("Scan Configuration")
        group_layout = QVBoxLayout(group)

        # Mode selector
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("Mode:"))
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("Precise (High Accuracy)", "precise")
        self._mode_combo.addItem("Fast (Quick Screening)", "fast")
        mode_layout.addWidget(self._mode_combo)
        mode_layout.addStretch()
        group_layout.addLayout(mode_layout)

        # Folder selection
        folder_layout = QHBoxLayout()
        folder_layout.addWidget(QLabel("Folder:"))
        self._folder_input = QLineEdit()
        self._folder_input.setPlaceholderText("Select a folder to scan...")
        folder_layout.addWidget(self._folder_input)
        browse_btn = QPushButton("Browse")
        browse_btn.clicked.connect(self._on_browse)
        folder_layout.addWidget(browse_btn)
        group_layout.addLayout(folder_layout)

        # Scan buttons
        btn_layout = QHBoxLayout()
        self._scan_btn = QPushButton("Start Scan")
        self._scan_btn.setEnabled(False)
        self._scan_btn.setStyleSheet(
            "QPushButton:enabled { background-color: #1a73e8; color: white; font-weight: bold; }"
        )
        self._scan_btn.clicked.connect(self._on_start_scan)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_stop_scan)
        btn_layout.addWidget(self._scan_btn)
        btn_layout.addWidget(self._stop_btn)
        btn_layout.addStretch()
        group_layout.addLayout(btn_layout)

        # Progress
        self._progress_bar = QProgressBar()
        self._progress_bar.setVisible(False)
        group_layout.addWidget(self._progress_bar)
        self._progress_label = QLabel("")
        group_layout.addWidget(self._progress_label)

        layout.addWidget(group)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def set_person(self, person_id: str) -> None:
        self._person_id = person_id
        self._scan_btn.setEnabled(True)

    def start_scan(self, pipeline, person_id: str, folder_path: str, mode: str) -> None:
        from ui.workers.scan_worker import ScanWorker

        self._scan_worker = ScanWorker(pipeline, person_id, folder_path, mode)
        self._scan_worker.progress.connect(self._on_scan_progress)
        self._scan_worker.image_result.connect(self._on_image_result)
        self._scan_worker.finished.connect(self._on_scan_finished)
        self._scan_worker.error.connect(self._on_scan_error)
        self._scan_worker.start()

        self._scan_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._progress_bar.setVisible(True)
        self._progress_bar.setValue(0)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Folder to Scan")
        if folder:
            self._folder_input.setText(folder)

    def _on_start_scan(self) -> None:
        folder = self._folder_input.text().strip()
        if not folder:
            QMessageBox.warning(self, "Warning", "Please select a folder to scan.")
            return
        mode = self._mode_combo.currentData()
        self.scan_requested.emit(folder, mode)

    def _on_stop_scan(self) -> None:
        if self._scan_worker and self._scan_worker.isRunning():
            self._scan_worker.cancel()
            self._scan_worker.wait(3000)
        self._scan_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)

    def _on_scan_progress(self, current: int, total: int, matched: int) -> None:
        self._progress_bar.setMaximum(total)
        self._progress_bar.setValue(current)
        self._progress_label.setText(f"Processing {current}/{total} images — {matched} matched")
        self.scan_progress.emit(current, total, matched)

    def _on_image_result(self, path: str, is_matched: bool, confidence: float, marked_path: str) -> None:
        self.scan_image_result.emit(path, is_matched, confidence, marked_path)

    def _on_scan_finished(self, session_id: str, summary: dict) -> None:
        self._scan_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._progress_bar.setVisible(False)
        total = summary.get("total", 0)
        matched = summary.get("matched_count", 0)
        self._progress_label.setText(f"Done: {matched}/{total} matched")
        self.scan_finished.emit(session_id, summary)

    def _on_scan_error(self, error_msg: str) -> None:
        self._scan_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._progress_bar.setVisible(False)
        QMessageBox.critical(self, "Scan Error", error_msg)
