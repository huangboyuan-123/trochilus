"""
Trochilus — Global Configuration Constants
All tunable parameters for face detection, recognition, and few-shot learning.
"""
import os
from pathlib import Path

# ============================================================
# Paths
# ============================================================
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "weights"
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "trochilus.db"
LOG_DIR = BASE_DIR / "logs"
NEGATIVE_BANK_DIR = DATA_DIR / "negative_bank"

# Ensure critical directories exist
LOG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Face Detection (MTCNN)
# ============================================================
MTCNN_MIN_FACE_SIZE = 40          # px
MTCNN_THRESHOLDS = (0.6, 0.7, 0.8)  # P-Net, R-Net, O-Net
MTCNN_DEVICE = "auto"             # 'auto', 'cuda', 'cpu'
IMAGE_MAX_DIM = 1080              # Resize long edge before detection

# ============================================================
# Face Alignment
# ============================================================
FACE_TARGET_SIZE = (160, 160)     # InceptionResnetV1 standard (160); ArcFace ONNX uses 112
FACE_NORMALIZE_MEAN = (0.5, 0.5, 0.5)
FACE_NORMALIZE_STD = (0.5, 0.5, 0.5)

# ============================================================
# Quality Assessment Thresholds
# ============================================================
MIN_BRIGHTNESS = 60.0             # Minimum mean pixel intensity
MAX_BRIGHTNESS = 240.0            # Maximum mean pixel intensity
MAX_BLUR_VARIANCE = 150.0         # Laplacian variance: higher = sharper
MAX_POSE_ANGLE_DEG = 45.0         # Maximum yaw/pitch deviation
MIN_FACE_SIZE_RATIO = 0.08        # Face must be at least 8% of image area

# ============================================================
# Feature Extraction (ArcFace R100)
# ============================================================
EMBEDDING_DIM = 512
ARCFACE_MODEL_NAME = "arcface_r100_v1"   # Optional ONNX upgrade
INSIGHTFACE_MODEL_DIR = None             # Optional

# ============================================================
# Few-Shot Learning
# ============================================================
FEWSHOT_EPOCHS = 100
FEWSHOT_LR = 1e-3
FEWSHOT_BATCH_SIZE = 16
FEWSHOT_HIDDEN_DIM = 256
FEWSHOT_DROPOUT = 0.3
FEWSHOT_WEIGHT_DECAY = 1e-4
FEWSHOT_EARLY_STOPPING = 15       # Patience epochs
FEWSHOT_VAL_SPLIT = 0.2           # 20% validation split
AUGMENTATION_COUNT = 10           # Augmented variants per source image

# ============================================================
# Two-Tier Matching Thresholds
# ============================================================
TIER1_THRESHOLD = 0.55            # Cosine similarity: candidate minimum
TIER1_FAST_REJECT = 0.30          # Cosine similarity: immediate reject
TIER2_FAST_THRESHOLD = 0.65       # Fast mode: 2nd cosine threshold
TIER2_PRECISE_THRESHOLD = 0.85    # Precise mode: few-shot confidence

# ============================================================
# File Processing
# ============================================================
SUPPORTED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff', '.tif'}
BATCH_SIZE = 16                   # Images per GPU batch
SCAN_RECURSIVE = True             # Recurse into subdirectories

# ============================================================
# GPU / Hardware
# ============================================================
DEVICE = "auto"                   # 'auto', 'cuda', 'cpu'
CUDA_MEMORY_FRACTION = 0.8
USE_FP16 = True                   # Half precision for faster inference

# ============================================================
# UI Defaults
# ============================================================
WINDOW_TITLE = "Trochilus — 小样本高精度人脸标记检索"
WINDOW_WIDTH = 1600
WINDOW_HEIGHT = 960
THEME_DARK = True
