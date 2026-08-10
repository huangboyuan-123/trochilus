"""
Trochilus — Few-Shot Binary Classifier Head
A lightweight MLP head that sits on top of the frozen ArcFace backbone.

Architecture:
    Frozen ArcFace R100 (512d)
      ↓
    Linear(512 → 256) + BatchNorm1d + ReLU + Dropout(0.3)
      ↓
    Linear(256 → 2)  →  [negative_logit, positive_logit]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.settings import (
    EMBEDDING_DIM,
    FEWSHOT_HIDDEN_DIM,
    FEWSHOT_DROPOUT,
)


class BinaryClassifierHead(nn.Module):
    """
    Binary classification head for few-shot face verification.

    Takes ArcFace 512-d embeddings as input and outputs 2-class logits.
    Designed to be trained from scratch per person while the backbone
    remains frozen.
    """

    def __init__(
        self,
        input_dim: int = EMBEDDING_DIM,
        hidden_dim: int = FEWSHOT_HIDDEN_DIM,
        dropout: float = FEWSHOT_DROPOUT,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 2)

        # Initialize weights
        self._init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, input_dim) ArcFace embeddings.

        Returns:
            (B, 2) raw logits [neg_logit, pos_logit].
        """
        x = self.fc1(x)
        x = self.bn(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get class probabilities via softmax.

        Args:
            x: (B, input_dim) embeddings.

        Returns:
            (B, 2) probabilities — [P(negative), P(positive)].
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    def get_positive_confidence(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convenience: return P(positive) for each sample.

        Args:
            x: (B, input_dim) embeddings.

        Returns:
            (B,) confidence scores for the positive class.
        """
        proba = self.predict_proba(x)
        return proba[:, 1]  # index 1 = positive class

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def get_config(self) -> dict:
        """Return model config for reconstruction."""
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout.p,
        }

    @classmethod
    def from_config(cls, config: dict) -> "BinaryClassifierHead":
        """Reconstruct from config dict."""
        return cls(
            input_dim=config["input_dim"],
            hidden_dim=config["hidden_dim"],
            dropout=config.get("dropout", FEWSHOT_DROPOUT),
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
