"""
Trochilus — Image Viewer
Enlarged view of marked/matched images.
"""
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


class ImageViewer(QWidget):
    """Scrollable full-size image viewer."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Image Viewer")
        self.resize(800, 600)

        layout = QVBoxLayout(self)
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._label = QLabel()
        self._label.setAlignment(Qt.AlignCenter)
        self._scroll.setWidget(self._label)
        layout.addWidget(self._scroll)

    def load_image(self, path: str) -> None:
        """Load and display an image."""
        if Path(path).exists():
            pixmap = QPixmap(path)
            if not pixmap.isNull():
                self._label.setPixmap(
                    pixmap.scaled(
                        self._scroll.size(),
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation,
                    )
                )
                self.setWindowTitle(f"Viewer — {Path(path).name}")
