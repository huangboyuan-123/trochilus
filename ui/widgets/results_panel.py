"""
Trochilus — Results Panel (Right Bottom)
Shows scan results as a thumbnail gallery. Each matched image
displays red face-marking boxes. Click any thumbnail to view full size.
"""
from __future__ import annotations
import logging
import os
import subprocess
from pathlib import Path

from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QPixmap, QIcon
from PySide6.QtWidgets import (
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
    QGridLayout,
)

logger = logging.getLogger(__name__)

_THUMB_SIZE = 260         # px, square thumbnail
_COLS = 3                  # thumbnails per row


class ThumbnailCard(QFrame):
    """A single result card: thumbnail image + label + confidence."""
    clicked = Signal(dict)

    def __init__(self, result: dict, parent=None):
        super().__init__(parent)
        self._result = result
        self.setFixedSize(_THUMB_SIZE + 16, _THUMB_SIZE + 52)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Double-click to view full size")
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Image thumbnail
        img_label = QLabel()
        img_label.setFixedSize(_THUMB_SIZE, _THUMB_SIZE)
        img_label.setAlignment(Qt.AlignCenter)
        img_label.setStyleSheet("background: #11111b; border: 1px solid #45475a;")

        img_path = self._result.get("marked_path") or self._result.get("image_path", "")
        if img_path and Path(img_path).exists():
            pix = QPixmap(img_path)
            if not pix.isNull():
                pix = pix.scaled(_THUMB_SIZE, _THUMB_SIZE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                img_label.setPixmap(pix)

        layout.addWidget(img_label)

        # Filename + confidence
        fname = Path(self._result["image_path"]).name
        if len(fname) > 24:
            fname = fname[:22] + ".."
        label_text = fname
        conf = self._result.get("max_confidence")
        if conf is not None:
            label_text += f"\nconf: {conf:.2f}"

        text_label = QLabel(label_text)
        text_label.setAlignment(Qt.AlignCenter)
        text_label.setStyleSheet("font-size: 10px; color: #a6adc8;")
        layout.addWidget(text_label)

    def mouseDoubleClickEvent(self, event):
        self.clicked.emit(self._result)


class ResultsPanel(QWidget):
    """
    Gallery of scan results.
    Matched images appear first (with red boxes), unmatched follow.
    """

    view_image_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._results: list[dict] = []
        self._output_dir = ""
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        group = QGroupBox("Results")
        group_layout = QVBoxLayout(group)

        # Stats + actions
        top = QHBoxLayout()
        self._stats_label = QLabel("No scan results yet.")
        top.addWidget(self._stats_label)
        top.addStretch()

        self._open_btn = QPushButton("Open Folder")
        self._open_btn.setEnabled(False)
        self._open_btn.clicked.connect(self._on_open_folder)
        top.addWidget(self._open_btn)

        self._clear_btn = QPushButton("Clear")
        self._clear_btn.clicked.connect(self.clear)
        top.addWidget(self._clear_btn)

        group_layout.addLayout(top)

        # Scrollable thumbnail grid
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._grid_container = QWidget()
        self._grid = QGridLayout(self._grid_container)
        self._grid.setSpacing(8)
        self._scroll.setWidget(self._grid_container)
        group_layout.addWidget(self._scroll)

        layout.addWidget(group)

    # ------------------------------------------------------------------
    # Public — called during/after scan
    # ------------------------------------------------------------------

    def add_result(self, image_path: str, is_matched: bool,
                   confidence: float, marked_path: str) -> None:
        """Called for each image as the scan progresses."""
        r = {
            "image_path": image_path,
            "is_matched": is_matched,
            "max_confidence": confidence,
            "marked_path": marked_path,
        }
        self._results.append(r)
        self._refresh_gallery()

    def set_output_dir(self, path: str) -> None:
        self._output_dir = path
        self._open_btn.setEnabled(bool(path))

    def clear(self) -> None:
        self._results.clear()
        self._output_dir = ""
        self._open_btn.setEnabled(False)
        self._stats_label.setText("No scan results yet.")
        self._clear_grid()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _refresh_gallery(self) -> None:
        self._clear_grid()
        matched = [r for r in self._results if r.get("is_matched")]
        unmatched = [r for r in self._results if not r.get("is_matched")]
        all_sorted = matched + unmatched

        self._stats_label.setText(
            f"Matched: {len(matched)} / {len(self._results)}  |  "
            f"Folder: {self._output_dir}"
        )

        for i, r in enumerate(all_sorted):
            card = ThumbnailCard(r)
            card.clicked.connect(self._on_card_double_clicked)
            row, col = divmod(i, _COLS)
            self._grid.addWidget(card, row, col)

    def _clear_grid(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _on_card_double_clicked(self, result: dict) -> None:
        img_path = result.get("marked_path") or result.get("image_path", "")
        if img_path and Path(img_path).exists():
            self.view_image_requested.emit(img_path)

    def _on_open_folder(self) -> None:
        if self._output_dir and os.path.exists(self._output_dir):
            subprocess.Popen(f'explorer "{self._output_dir}"')
