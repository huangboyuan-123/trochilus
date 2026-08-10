"""
Trochilus — Settings Dialog
Application preferences and configuration.
"""
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
)


class SettingsDialog(QDialog):
    """Preferences dialog for application configuration."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.resize(400, 300)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        form = QFormLayout()

        # Device
        self._device_combo = QComboBox()
        self._device_combo.addItems(["Auto", "CPU Only", "GPU (CUDA)"])
        form.addRow("Device:", self._device_combo)

        # Default mode
        self._mode_combo = QComboBox()
        self._mode_combo.addItems(["Precise", "Fast"])
        form.addRow("Default Mode:", self._mode_combo)

        # Scan recursive
        self._recursive_check = QCheckBox("Scan subdirectories")
        self._recursive_check.setChecked(True)
        form.addRow("", self._recursive_check)

        # Show unmatched
        self._show_unmatched_check = QCheckBox("Show unmatched faces (gray boxes)")
        self._show_unmatched_check.setChecked(True)
        form.addRow("", self._show_unmatched_check)

        layout.addLayout(form)

        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
