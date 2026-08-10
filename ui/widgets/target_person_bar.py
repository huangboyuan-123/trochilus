"""
Trochilus — Target Person Bar
Shows the current comparison target: name, source photos, model info.
Sits above the scan results so the user always sees who they're matching.
"""
from __future__ import annotations
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)


class TargetPersonBar(QWidget):
    """Compact bar showing current target person with source photos."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._person_data: dict | None = None
        self._setup_ui()

    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        box = QGroupBox("Target Person")
        box_layout = QHBoxLayout(box)
        box_layout.setContentsMargins(8, 4, 8, 4)
        box_layout.setSpacing(12)

        # Left: person info
        info_layout = QVBoxLayout()
        info_layout.setSpacing(2)

        self._name_label = QLabel("—")
        self._name_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #cdd6f4;")
        info_layout.addWidget(self._name_label)

        self._mode_label = QLabel("")
        self._mode_label.setStyleSheet("font-size: 11px; color: #a6adc8;")
        info_layout.addWidget(self._mode_label)

        self._acc_label = QLabel("")
        self._acc_label.setStyleSheet("font-size: 11px; color: #a6e3a1;")
        info_layout.addWidget(self._acc_label)

        box_layout.addLayout(info_layout)

        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("background: #45475a;")
        box_layout.addWidget(sep)

        # Right: source photo thumbnails
        self._photos_layout = QHBoxLayout()
        self._photos_layout.setSpacing(6)
        box_layout.addLayout(self._photos_layout)

        box_layout.addStretch()
        layout.addWidget(box)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def set_person(self, person: dict | None, source_paths: list[str] | None = None) -> None:
        """
        Update the bar for a person.

        Args:
            person: Person dict from DB (id, name, state, model_metrics, ...)
            source_paths: Original source image paths used for training.
        """
        self._person_data = person

        if person is None:
            self._name_label.setText("No person selected")
            self._mode_label.setText("")
            self._acc_label.setText("")
            self._clear_photos()
            return

        name = person.get("name", "Unknown")
        state = person.get("state", "?")
        import json
        metrics_str = person.get("model_metrics", "{}")
        try:
            metrics = json.loads(metrics_str) if isinstance(metrics_str, str) else metrics_str
        except (json.JSONDecodeError, TypeError):
            metrics = {}
        val_acc = metrics.get("val_acc", 0)

        self._name_label.setText(f" {name}")
        self._mode_label.setText(f" State: {state}  |  Mode: Precise")
        self._acc_label.setText(f" Val Accuracy: {val_acc:.1%}")

        # Load source photos
        self._clear_photos()
        if source_paths:
            for sp in source_paths[:3]:  # max 3 thumbnails
                p = Path(sp)
                if p.exists():
                    pix = QPixmap(str(p))
                    if not pix.isNull():
                        pix = pix.scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                        lbl = QLabel()
                        lbl.setPixmap(pix)
                        lbl.setFixedSize(64, 64)
                        lbl.setStyleSheet("border: 1px solid #45475a; border-radius: 3px;")
                        lbl.setToolTip(p.name)
                        self._photos_layout.addWidget(lbl)

    def _clear_photos(self):
        while self._photos_layout.count():
            item = self._photos_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
