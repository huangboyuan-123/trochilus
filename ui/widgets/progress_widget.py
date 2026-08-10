"""
Trochilus — Progress Widget
Reusable progress display with bar + log output.
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QProgressBar,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class ProgressWidget(QWidget):
    """Combined progress bar and log text display."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._progress_bar = QProgressBar()
        layout.addWidget(self._progress_bar)

        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumHeight(120)
        self._log.setStyleSheet("QTextEdit { background: #1e1e1e; color: #aaa; font-size: 11px; }")
        layout.addWidget(self._log)

    def set_progress(self, value: int, maximum: int = 100) -> None:
        self._progress_bar.setMaximum(maximum)
        self._progress_bar.setValue(value)

    def append_log(self, message: str) -> None:
        self._log.append(message)

    def reset(self) -> None:
        self._progress_bar.reset()
        self._log.clear()
