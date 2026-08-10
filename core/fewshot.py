"""
Trochilus — Few-Shot Learning Engine
Orchestrates the training of person-specific binary classifiers
and provides inference for the two-tier verification pipeline.

Key design:
  - Backbone (ArcFace R100) is FROZEN during training.
  - Only the BinaryClassifierHead is trained.
  - Negative samples come from a built-in face bank.
  - Training uses AdamW + CrossEntropyLoss + early stopping.
"""
from __future__ import annotations
import logging
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config.settings import (
    EMBEDDING_DIM,
    FEWSHOT_EPOCHS,
    FEWSHOT_LR,
    FEWSHOT_BATCH_SIZE,
    FEWSHOT_HIDDEN_DIM,
    FEWSHOT_DROPOUT,
    FEWSHOT_WEIGHT_DECAY,
    FEWSHOT_EARLY_STOPPING,
    FEWSHOT_VAL_SPLIT,
)
from models.classifier import BinaryClassifierHead

logger = logging.getLogger(__name__)


class FewShotTrainer:
    """
    Trains a person-specific binary classifier head.

    Usage:
        trainer = FewShotTrainer(backbone, device="cuda")
        metrics = trainer.train(positive_embeddings, negative_embeddings)
        trainer.save_model("path/to/person_head.pt")
    """

    def __init__(
        self,
        backbone,  # ArcFaceBackbone — we only need .extract() for embeddings
        device: str = "cpu",
        hidden_dim: int = FEWSHOT_HIDDEN_DIM,
        dropout: float = FEWSHOT_DROPOUT,
    ):
        self._backbone = backbone
        self._device = torch.device(device)
        self._hidden_dim = hidden_dim
        self._dropout = dropout
        self._head: BinaryClassifierHead | None = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        positive_samples: list[np.ndarray],
        negative_samples: list[np.ndarray],
        epochs: int = FEWSHOT_EPOCHS,
        batch_size: int = FEWSHOT_BATCH_SIZE,
        lr: float = FEWSHOT_LR,
        weight_decay: float = FEWSHOT_WEIGHT_DECAY,
        early_stopping_patience: int = FEWSHOT_EARLY_STOPPING,
        val_split: float = FEWSHOT_VAL_SPLIT,
        progress_callback: Callable[[int, float, float], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict:
        """
        Train the binary classifier head.

        Args:
            positive_samples: List of (512,) embeddings for target person.
            negative_samples: List of (512,) embeddings for other people.
            epochs: Max training epochs.
            batch_size: Mini-batch size.
            lr: Learning rate for AdamW.
            weight_decay: L2 regularization strength.
            early_stopping_patience: Stop if val loss doesn't improve for N epochs.
            val_split: Fraction of data held out for validation.
            progress_callback: Called with (epoch, train_loss, val_loss) each epoch.
            cancel_check: If returns True, training is aborted.

        Returns:
            Dict with keys: val_acc, val_loss, best_epoch, total_epochs, train_time_sec.
        """
        if len(positive_samples) == 0:
            raise ValueError("No positive samples provided.")
        if len(negative_samples) == 0:
            raise ValueError("No negative samples provided.")

        # Build dataset
        X, y = self._build_dataset(positive_samples, negative_samples)
        X_train, y_train, X_val, y_val = self._split(X, y, val_split)

        train_loader = DataLoader(
            TensorDataset(X_train, y_train),
            batch_size=min(batch_size, len(X_train)),
            shuffle=True,
        )
        val_loader = DataLoader(
            TensorDataset(X_val, y_val),
            batch_size=min(batch_size, len(X_val)),
            shuffle=False,
        )

        # Create fresh head
        self._head = BinaryClassifierHead(
            input_dim=EMBEDDING_DIM,
            hidden_dim=self._hidden_dim,
            dropout=self._dropout,
        ).to(self._device)

        optimizer = torch.optim.AdamW(
            self._head.parameters(), lr=lr, weight_decay=weight_decay
        )
        criterion = nn.CrossEntropyLoss()

        best_val_loss = float("inf")
        best_state = None
        best_epoch = 0
        patience_counter = 0

        t_start = time.time()

        for epoch in range(1, epochs + 1):
            # Cancel check
            if cancel_check and cancel_check():
                logger.info("Training cancelled at epoch %d", epoch)
                break

            # Train phase
            self._head.train()
            train_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(self._device), yb.to(self._device)
                optimizer.zero_grad()
                logits = self._head(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * xb.size(0)
            train_loss /= len(train_loader.dataset)

            # Validation phase
            self._head.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(self._device), yb.to(self._device)
                    logits = self._head(xb)
                    loss = criterion(logits, yb)
                    val_loss += loss.item() * xb.size(0)
                    preds = logits.argmax(dim=1)
                    val_correct += (preds == yb).sum().item()
                    val_total += yb.size(0)
            val_loss /= len(val_loader.dataset)
            val_acc = val_correct / val_total if val_total > 0 else 0.0

            if progress_callback:
                progress_callback(epoch, train_loss, val_loss)

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in self._head.state_dict().items()}
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= early_stopping_patience:
                logger.info("Early stopping at epoch %d (patience=%d)", epoch, early_stopping_patience)
                break

        train_time = time.time() - t_start

        # Restore best weights
        if best_state is not None:
            self._head.load_state_dict(best_state)

        # Final evaluation
        self._head.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(self._device), yb.to(self._device)
                preds = self._head(xb).argmax(dim=1)
                val_correct += (preds == yb).sum().item()
                val_total += yb.size(0)
        final_val_acc = val_correct / val_total if val_total > 0 else 0.0

        metrics = {
            "val_acc": final_val_acc,
            "val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "total_epochs": epoch,
            "train_time_sec": round(train_time, 1),
        }
        logger.info(
            "Few-shot training complete: val_acc=%.3f, best_epoch=%d, time=%.1fs",
            final_val_acc, best_epoch, train_time,
        )
        return metrics

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def save_model(self, path: str | Path) -> None:
        """
        Save classifier head weights + config to a .pt file.

        Args:
            path: Output file path (e.g. 'models/alice_head.pt').
        """
        if self._head is None:
            raise RuntimeError("No trained model to save.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "state_dict": self._head.state_dict(),
            "config": self._head.get_config(),
            "hidden_dim": self._hidden_dim,
            "dropout": self._dropout,
        }
        torch.save(checkpoint, path)
        logger.info("Classifier head saved to %s", path)

    def load_model(self, path: str | Path) -> None:
        """
        Load a previously trained classifier head.

        Args:
            path: Path to .pt checkpoint file.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        checkpoint = torch.load(path, map_location=self._device, weights_only=False)
        config = checkpoint["config"]

        self._head = BinaryClassifierHead.from_config(config).to(self._device)
        self._head.load_state_dict(checkpoint["state_dict"])
        self._head.eval()
        logger.info("Classifier head loaded from %s", path)

    @property
    def head(self) -> BinaryClassifierHead | None:
        return self._head

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_dataset(
        self,
        positives: list[np.ndarray],
        negatives: list[np.ndarray],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build (X, y) tensors where y=1 for positive, y=0 for negative."""
        X_list = []
        y_list = []

        for emb in positives:
            X_list.append(torch.from_numpy(emb).float())
            y_list.append(1)

        for emb in negatives:
            X_list.append(torch.from_numpy(emb).float())
            y_list.append(0)

        X = torch.stack(X_list)  # (N, 512)
        y = torch.tensor(y_list, dtype=torch.long)  # (N,)
        return X, y

    @staticmethod
    def _split(
        X: torch.Tensor, y: torch.Tensor, val_split: float
    ) -> tuple[torch.Tensor, ...]:
        """Stratified or random train/val split."""
        n = len(y)
        n_val = max(1, int(n * val_split))

        # Simple random split (sufficient for small N in few-shot)
        perm = torch.randperm(n)
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]

        return (
            X[train_idx],
            y[train_idx],
            X[val_idx],
            y[val_idx],
        )


# ======================================================================
# Few-Shot Inference
# ======================================================================


class FewShotInference:
    """
    Lightweight inference wrapper for a trained binary classifier head.

    Extracts embeddings using the frozen backbone, then classifies
    with the person-specific head.
    """

    def __init__(self, backbone, device: str = "cpu"):
        """
        Args:
            backbone: ArcFaceBackbone instance (shared, frozen).
            device: 'cpu' or 'cuda'.
        """
        self._backbone = backbone
        self._device = torch.device(device)
        self._head: BinaryClassifierHead | None = None
        self._is_loaded = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_model(self, path: str | Path) -> None:
        """Load a trained classifier head checkpoint."""
        path = Path(path)
        checkpoint = torch.load(path, map_location=self._device, weights_only=False)
        config = checkpoint["config"]

        self._head = BinaryClassifierHead.from_config(config).to(self._device)
        self._head.load_state_dict(checkpoint["state_dict"])
        self._head.eval()
        self._is_loaded = True
        logger.info("FewShotInference model loaded from %s", path)

    def predict(
        self, face_image_or_embedding: np.ndarray | torch.Tensor
    ) -> tuple[bool, float]:
        """
        Classify a single face as target or non-target.

        Args:
            face_image_or_embedding: Either a (112, 112, 3) BGR face image
                                     or a pre-extracted (512,) embedding.

        Returns:
            (is_match: bool, confidence: float) where confidence is P(positive).
        """
        if not self._is_loaded:
            raise RuntimeError("No model loaded. Call .load_model() first.")

        embedding = self._to_embedding(face_image_or_embedding)
        with torch.no_grad():
            x = embedding.unsqueeze(0).to(self._device)  # (1, 512)
            confidence = self._head.get_positive_confidence(x).item()

        is_match = confidence >= 0.5
        return is_match, confidence

    def predict_batch(
        self, face_images_or_embeddings: list,
    ) -> tuple[list[bool], list[float]]:
        """
        Batch classification.

        Args:
            face_images_or_embeddings: List of face images or (512,) embeddings.

        Returns:
            (is_match_list, confidence_list).
        """
        if not self._is_loaded:
            raise RuntimeError("No model loaded. Call .load_model() first.")

        embeddings = []
        for item in face_images_or_embeddings:
            emb = self._to_embedding(item)
            embeddings.append(emb)

        X = torch.stack(embeddings).to(self._device)  # (N, 512)
        with torch.no_grad():
            confidences = self._head.get_positive_confidence(X).cpu().tolist()

        is_matches = [c >= 0.5 for c in confidences]
        return is_matches, confidences

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    def unload(self) -> None:
        """Release the head from memory."""
        self._head = None
        self._is_loaded = False

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _to_embedding(
        self, item: np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        """Normalize input to a (512,) torch.Tensor embedding."""
        if isinstance(item, torch.Tensor):
            emb = item.float()
        elif item.ndim == 3:
            # It's a face image, extract embedding
            emb_np = self._backbone.extract(item)
            emb = torch.from_numpy(emb_np).float()
        elif item.ndim == 1:
            # It's already an embedding
            emb = torch.from_numpy(item).float() if isinstance(item, np.ndarray) else item.float()
        else:
            raise ValueError(f"Unexpected input shape: {item.shape}")

        return emb.to(self._device)
