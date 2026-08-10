"""
Trochilus — Person Panel (Left Sidebar)
Manages the list of modeled persons and photo upload for new persons.
"""
import logging
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

logger = logging.getLogger(__name__)


class PersonPanel(QWidget):
    """
    Left sidebar panel for person management.

    Signals:
        person_selected(person_id: str) — user clicked a person in the list.
        training_requested(name: str, image_paths: list[str]) — user wants to train.
    """

    person_selected = Signal(str)
    training_requested = Signal(str, list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image_paths: list[str] = []
        self._training_worker = None
        self._setup_ui()

    # ------------------------------------------------------------------
    # UI Setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        # --- Person list ---
        list_group = QGroupBox("Persons")
        list_layout = QVBoxLayout(list_group)

        self._person_list = QListWidget()
        self._person_list.currentItemChanged.connect(self._on_selection_changed)
        list_layout.addWidget(self._person_list)

        btn_layout = QHBoxLayout()
        self._add_btn = QPushButton("+ New")
        self._add_btn.clicked.connect(self._on_add_person)
        self._delete_btn = QPushButton("- Delete")
        self._delete_btn.clicked.connect(self._on_delete_person)
        btn_layout.addWidget(self._add_btn)
        btn_layout.addWidget(self._delete_btn)
        list_layout.addLayout(btn_layout)

        layout.addWidget(list_group)

        # --- Upload section ---
        upload_group = QGroupBox("Source Photos")
        upload_layout = QVBoxLayout(upload_group)

        self._name_input = QLineEdit()
        self._name_input.setPlaceholderText("Person name...")
        self._name_input.textChanged.connect(self._update_train_btn_state)
        upload_layout.addWidget(self._name_input)

        self._upload_btn = QPushButton("Upload Photos (2-3)")
        self._upload_btn.clicked.connect(self._on_upload)
        upload_layout.addWidget(self._upload_btn)

        self._preview_label = QLabel("No photos selected")
        self._preview_label.setAlignment(Qt.AlignCenter)
        self._preview_label.setMinimumHeight(80)
        self._preview_label.setStyleSheet("border: 1px dashed #555; border-radius: 4px;")
        upload_layout.addWidget(self._preview_label)

        self._train_btn = QPushButton("Start Training")
        self._train_btn.setEnabled(False)
        self._train_btn.setStyleSheet(
            "QPushButton:enabled { background-color: #1a73e8; color: white; font-weight: bold; }"
        )
        self._train_btn.clicked.connect(self._on_start_training)
        upload_layout.addWidget(self._train_btn)

        layout.addWidget(upload_group)
        layout.addStretch()

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def add_person(self, person_id: str, name: str, state: str = "created") -> None:
        """Add a person to the list widget."""
        item = QListWidgetItem(f"{name}  [{state}]")
        item.setData(Qt.UserRole, person_id)
        self._person_list.addItem(item)

    def refresh_list(self, persons: list[dict]) -> None:
        """Rebuild the person list from DB records."""
        self._person_list.clear()
        for p in persons:
            state_icon = {"ready": "✓", "modeling": "⏳", "error": "✗", "created": "○"}.get(
                p.get("state", "created"), "?"
            )
            item = QListWidgetItem(f"{state_icon} {p['name']}")
            item.setData(Qt.UserRole, p["id"])
            self._person_list.addItem(item)

    def start_training(self, pipeline, person_name: str, image_paths: list[str]) -> None:
        """Launch background training via the pipeline."""
        from ui.workers.training_worker import TrainingWorker

        self._training_worker = TrainingWorker(pipeline, person_name, image_paths)
        self._training_worker.progress.connect(self._on_training_progress)
        self._training_worker.finished.connect(self._on_training_finished)
        self._training_worker.error.connect(self._on_training_error)
        self._training_worker.start()

        self._train_btn.setEnabled(False)
        self._train_btn.setText("Training...")

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_selection_changed(self, current: QListWidgetItem, previous: QListWidgetItem) -> None:
        if current:
            person_id = current.data(Qt.UserRole)
            self.person_selected.emit(person_id)

    def _on_add_person(self) -> None:
        self._image_paths.clear()
        self._name_input.clear()
        self._preview_label.setText("No photos selected")
        self._train_btn.setEnabled(False)

    def _on_delete_person(self) -> None:
        current = self._person_list.currentItem()
        if current:
            person_id = current.data(Qt.UserRole)
            reply = QMessageBox.question(
                self, "Confirm", f"Delete this person?\nAll associated data will be removed.",
            )
            if reply == QMessageBox.Yes:
                self._person_list.takeItem(self._person_list.row(current))
                # Caller should handle DB deletion via pipeline

    def _on_upload(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select 2-3 face photos",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if files:
            if len(files) < 2:
                QMessageBox.warning(self, "Warning", "Please select at least 2 photos for few-shot learning.")
                return
            if len(files) > 5:
                QMessageBox.warning(self, "Warning", "Please select at most 5 photos (recommended: 2-3).")
                return
            self._image_paths = files
            self._preview_label.setText(f"{len(files)} photos selected:\n" + "\n".join(Path(f).name for f in files))
            self._update_train_btn_state()

    def _update_train_btn_state(self) -> None:
        """Enable Start Training only when name is entered AND >= 2 photos selected."""
        has_name = bool(self._name_input.text().strip())
        has_photos = len(self._image_paths) >= 2
        self._train_btn.setEnabled(has_name and has_photos)

    def _on_start_training(self) -> None:
        name = self._name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Warning", "Please enter a person name.")
            return
        if len(self._image_paths) < 2:
            QMessageBox.warning(self, "Warning", "Please select at least 2 source photos.")
            return
        self.training_requested.emit(name, self._image_paths)

    def _on_training_progress(self, pct: int, message: str) -> None:
        self._train_btn.setText(f"Training... {pct}%")

    def _on_training_finished(self, person_id: str, metrics: dict) -> None:
        self._train_btn.setText("Start Training")
        self._train_btn.setEnabled(True)
        QMessageBox.information(
            self, "Success",
            f"Training complete!\nValidation accuracy: {metrics.get('val_acc', 0):.1%}",
        )
        self.person_selected.emit(person_id)

    def _on_training_error(self, error_msg: str) -> None:
        self._train_btn.setText("Start Training")
        self._train_btn.setEnabled(True)
        QMessageBox.critical(self, "Training Failed", error_msg)
