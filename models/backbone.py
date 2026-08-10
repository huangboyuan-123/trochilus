"""
Trochilus — Face Recognition Backbone
Dual-backbone architecture:
  1. PRIMARY (always available): InceptionResnetV1 pretrained on VGGFace2
     via facenet-pytorch. 512-d embeddings. No external downloads needed.
  2. OPTIONAL (higher accuracy): ArcFace R100 / R50 ONNX via onnxruntime.
     Requires manually downloading the ONNX model file.

Both backbones output L2-normalized 512-d embeddings.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from config.settings import (
    EMBEDDING_DIM,
    FACE_TARGET_SIZE,
    DEVICE,
)

logger = logging.getLogger(__name__)

# Known ArcFace ONNX model filenames (searched in order)
_KNOWN_ONNX_FILES = [
    "arcface_r100_v1.onnx",
    "w600k_r50.onnx",
    "glintr100.onnx",
]

# ONNX model search paths
_ONNX_SEARCH_DIRS = [
    lambda: Path(os.environ.get("TROCHILUS_MODEL_DIR", "")),
    lambda: Path(__file__).resolve().parent.parent / "weights",
    lambda: Path.home() / ".insightface" / "models",
    lambda: Path.home() / ".insightface" / "models" / "buffalo_l",
    lambda: Path.home() / ".insightface" / "models" / "arcface_r100_v1",
    lambda: Path.cwd() / "weights",
]


class ArcFaceBackbone:
    """
    Face recognition backbone.

    By default, uses InceptionResnetV1 (VGGFace2) via facenet-pytorch.
    If an ArcFace ONNX model is found, it can be loaded for higher accuracy.

    Usage:
        backbone = ArcFaceBackbone()
        backbone.load()                         # Loads InceptionResnetV1
        embedding = backbone.extract(face_rgb)  # → (512,) np.float32

        # For ArcFace ONNX (optional):
        backbone.load_onnx("/path/to/model.onnx")
    """

    def __init__(
        self,
        device: str = DEVICE,
        embedding_dim: int = EMBEDDING_DIM,
    ):
        self._device_spec = device
        self._device = self._resolve_device(device)
        self._embedding_dim = embedding_dim
        self._model = None
        self._model_type: str | None = None  # 'inception_resnet_v1' or 'arcface_onnx'
        self._is_loaded = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def model_type(self) -> str | None:
        """Returns 'inception_resnet_v1' or 'arcface_onnx'."""
        return self._model_type

    def load(self) -> None:
        """
        Load the primary backbone (InceptionResnetV1 VGGFace2).
        This is always available — no external downloads needed.
        """
        if self._is_loaded:
            return

        logger.info("Loading InceptionResnetV1 (VGGFace2)...")
        from facenet_pytorch import InceptionResnetV1

        self._model = InceptionResnetV1(
            pretrained="vggface2",
            classify=False,
            device=self._device,
        )
        self._model.eval()
        self._model_type = "inception_resnet_v1"
        self._is_loaded = True
        logger.info("InceptionResnetV1 loaded (device=%s)", self._device)

    def load_onnx(self, model_path: str | Path | None = None) -> None:
        """
        Load an ArcFace ONNX model for higher accuracy.

        Args:
            model_path: Path to .onnx file, or None to auto-discover.

        Raises:
            FileNotFoundError: If no ONNX model is found.
        """
        import onnxruntime as ort

        onnx_path = Path(model_path) if model_path else self._find_onnx()
        if onnx_path is None:
            raise FileNotFoundError(
                "ArcFace ONNX model not found.\n\n"
                "Download from:\n"
                "  https://github.com/deepinsight/insightface/releases/tag/v0.7\n"
                "Place .onnx files in: ./weights/ or ~/.insightface/models/"
            )

        logger.info("Loading ArcFace ONNX: %s", onnx_path)

        providers = self._resolve_onnx_providers()
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._onnx_session = ort.InferenceSession(
            str(onnx_path), sess_options=sess_options, providers=providers
        )
        self._onnx_input = self._onnx_session.get_inputs()[0].name
        self._onnx_output = self._onnx_session.get_outputs()[0].name

        # Keep original model as fallback
        self._model_type = "arcface_onnx"
        self._is_loaded = True
        logger.info("ArcFace ONNX loaded (providers=%s)", providers)

    def extract(self, face_bgr: np.ndarray) -> np.ndarray:
        """
        Extract a 512-d normalized embedding from a face image.

        Args:
            face_bgr: Face image — (160, 160, 3) BGR for InceptionResnetV1,
                      or (112, 112, 3) BGR for ArcFace ONNX.

        Returns:
            L2-normalized (512,) float32 embedding.
        """
        if not self._is_loaded:
            raise RuntimeError("Backbone not loaded. Call .load() first.")

        if self._model_type == "arcface_onnx":
            return self._extract_onnx(face_bgr)
        else:
            return self._extract_facenet(face_bgr)

    def extract_batch(self, faces_bgr: list[np.ndarray]) -> np.ndarray:
        """Extract embeddings from a batch of face images."""
        if not faces_bgr:
            return np.empty((0, self._embedding_dim), dtype=np.float32)
        return np.stack([self.extract(f) for f in faces_bgr], axis=0)

    def unload(self) -> None:
        """Release model from memory."""
        self._model = None
        self._onnx_session = None
        self._model_type = None
        self._is_loaded = False
        logger.info("Backbone unloaded.")

    # ------------------------------------------------------------------
    # InceptionResnetV1 Inference
    # ------------------------------------------------------------------

    def _extract_facenet(self, face_bgr: np.ndarray) -> np.ndarray:
        """
        Extract embedding via InceptionResnetV1.

        Preprocessing:
          - Resize to 160x160 (if not already)
          - BGR → RGB
          - Standardize: (pixel - 127.5) / 128.0
          - HWC → CHW → BCHW
        """
        import cv2

        # Resize to 160x160 if needed
        h, w = face_bgr.shape[:2]
        if h != 160 or w != 160:
            face_bgr = cv2.resize(face_bgr, (160, 160))

        # BGR → RGB
        face_rgb = face_bgr[..., ::-1].copy()

        # Standardize
        face = (face_rgb.astype(np.float32) - 127.5) / 128.0

        # HWC → CHW
        tensor = torch.from_numpy(face).permute(2, 0, 1).unsqueeze(0)  # (1, 3, 160, 160)
        tensor = tensor.to(self._device)

        with torch.no_grad():
            embedding = self._model(tensor)  # (1, 512)

        # L2 normalize
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding.cpu().numpy().flatten().astype(np.float32)

    # ------------------------------------------------------------------
    # ArcFace ONNX Inference
    # ------------------------------------------------------------------

    def _extract_onnx(self, face_bgr: np.ndarray) -> np.ndarray:
        """
        Extract embedding via ArcFace ONNX model.

        Preprocessing:
          - Resize to 112x112 (if not already)
          - BGR → RGB
          - Normalize: (pixel - 127.5) / 127.5 → [-1, 1]
          - HWC → NCHW: (1, 3, 112, 112)
        """
        import cv2

        # ArcFace expects 112x112
        h, w = face_bgr.shape[:2]
        if h != 112 or w != 112:
            face_bgr = cv2.resize(face_bgr, (112, 112))

        # BGR → RGB → normalize
        face_rgb = face_bgr[..., ::-1]
        face_norm = (face_rgb.astype(np.float32) - 127.5) / 127.5

        # NCHW
        blob = np.transpose(face_norm, (2, 0, 1))  # (3, 112, 112)
        blob = np.expand_dims(blob, axis=0)          # (1, 3, 112, 112)

        outputs = self._onnx_session.run([self._onnx_output], {self._onnx_input: blob})
        embedding = outputs[0][0]  # (512,)

        # L2 normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding.astype(np.float32)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _find_onnx(self) -> Path | None:
        """Search for ArcFace ONNX model in known locations."""
        for dir_factory in _ONNX_SEARCH_DIRS:
            try:
                d = dir_factory()
            except Exception:
                continue
            if not d or not isinstance(d, Path) or not d.exists():
                continue
            for fname in _KNOWN_ONNX_FILES:
                candidate = d / fname
                if candidate.exists():
                    return candidate
            # Check subdirectories
            for sub in d.iterdir():
                if sub.is_dir():
                    for fname in _KNOWN_ONNX_FILES:
                        if (sub / fname).exists():
                            return sub / fname
        return None

    def _resolve_onnx_providers(self) -> list:
        import onnxruntime as ort
        available = ort.get_available_providers()
        if self._device_spec == "cpu":
            return ["CPUExecutionProvider"]
        pref = []
        if "CUDAExecutionProvider" in available:
            pref.append("CUDAExecutionProvider")
        if "CPUExecutionProvider" in available:
            pref.append("CPUExecutionProvider")
        return pref or available

    @staticmethod
    def _resolve_device(spec: str) -> torch.device:
        if spec == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(spec)
