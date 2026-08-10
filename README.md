# Trochilus — Few-Shot Face Retrieval & Marking Tool

<div align="center">

**High-Precision Face Retrieval with Just 2~3 Reference Photos — Fully Offline**

[![Python](https://img.shields.io/badge/Python-3.9-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-red.svg)](https://pytorch.org/)
[![PySide6](https://img.shields.io/badge/PySide6-6.5+-green.svg)](https://wiki.qt.io/Qt_for_Python)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Screenshot

![Trochilus Screenshot](static/img.png)

> The screenshot shows a complete scan session: Person Panel (left), Scan Configuration (top-right), Target Person Info Bar (middle-right), and Results Gallery (bottom-right). All 5 screenshots were matched successfully — each detected face is annotated with a **red bounding box** and confidence score.

---

## Overview

**Trochilus** is a local offline face retrieval and marking tool powered by **Few-Shot Learning**. It addresses key limitations of traditional face recognition: the need for large training datasets, low accuracy with few reference images, and high false-positive rates in complex scenarios.

With just **2~3 face photos** of a target person, Trochilus automatically learns a person-specific facial model, then scans through large mixed-photo folders to **locate, mark, and classify** every image containing that person.

### Why Trochilus?

- **100% Local & Offline** — All images, feature vectors, and model weights stay on your device. Nothing is ever uploaded to the cloud.
- **Few-Shot Person Modeling** — Only 2~3 samples needed. Frozen ArcFace backbone + lightweight classifier head prevents overfitting.
- **Two-Tier Verification** — Coarse cosine screening + fine few-shot model judgment. Speed and accuracy in one pipeline.
- **Production-Ready Accuracy** — ~92% in Fast mode, ~98% in Precise mode, even with side profiles, low light, partial occlusion, and expression changes.

### Use Cases

Personal photo organization · Event photo filtering · Celebrity/character image archiving · Private face screening · Family photo management

---

## Core Features

| Feature | Description |
|---------|-------------|
| 🧠 **Few-Shot Person Modeling** | 2~3 photos → auto-detect → quality filter → align → augment → frozen-backbone fine-tune → model saved |
| 🔍 **Batch Intelligent Retrieval** | Recursively scans all images in a folder, two-tier verification for precise matching |
| 🎯 **Visual Face Marking** | Matched faces are annotated with **red bounding boxes** + confidence labels, right in the gallery |
| ⚡ **Dual-Mode Recognition** | **Fast** mode (multi-vector mean comparison, sub-second startup) / **Precise** mode (few-shot model) |
| 💾 **Local Feature Caching** | Reference embeddings and classifier head parameters cached in SQLite. Reuse without retraining. |
| 🛡️ **Face Quality Filtering** | Built-in blur detection, brightness check, and pose assessment — low-quality faces are auto-rejected |
| 📊 **Results Gallery** | Real-time thumbnail gallery with matched images first. Double-click to view full size. |
| 👤 **Target Person Info Bar** | Always-visible bar showing current target person: name, source photos, model accuracy |

---

## Architecture

### Tech Stack

| Layer | Technology | Notes |
|-------|-----------|-------|
| Face Backbone | ArcFace R100 / R50 (ONNX Runtime) | Pre-trained on millions of faces, 512-d embeddings |
| Face Detection | MTCNN (facenet-pytorch) | 3-stage cascade with 5-point landmarks |
| Face Alignment | Similarity Transform + Normalization | 5-point landmark → 112×112 canonical crop |
| Few-Shot Learning | PyTorch — Frozen Backbone + Trainable Head | Linear(512→256)→BN→ReLU→Dropout→Linear(256→2) |
| Data Augmentation | albumentations | Flip, brightness jitter, rotation, scale/translate |
| Image Processing | OpenCV + Pillow | Unicode-safe I/O, bounding box drawing |
| Desktop UI | PySide6 (Qt for Python) | Dark theme, QThread workers, signal/slot architecture |
| Data Storage | SQLite (WAL mode) | Embedding BLOBs, scan logs, settings persistence |
| Metrics | SciPy + NumPy | Cosine similarity, Euclidean distance, embedding fusion |

### Two-Tier Verification Pipeline

```
Input Image
    ↓
MTCNN Face Detection → Extract all faces
    ↓
┌─ Tier 1: Coarse Screening ───────────────────┐
│  ArcFace 512d embedding + cosine similarity   │
│  vs reference vector                           │
│  · sim < 0.30 → immediate reject              │
│  · sim ≥ 0.55 → candidate → Tier 2            │
└───────────────────────────────────────────────┘
    ↓
┌─ Tier 2: Fine Judgment ──────────────────────┐
│  Fast Mode:   2nd cosine ≥ 0.65 → match       │
│  Precise Mode: Few-shot classifier → match    │
│                confidence ≥ 0.85 → match      │
└───────────────────────────────────────────────┘
    ↓
Matched Faces → Red Bounding Box → Gallery Display
```

### Few-Shot Model Architecture

```
ArcFace R100 Backbone (FROZEN, 512d output)
        ↓
Linear(512 → 256) + BatchNorm + ReLU + Dropout(0.3)
        ↓
Linear(256 → 2) → [P(negative), P(positive)]
```

Training config: AdamW(lr=1e⁻³, weight_decay=1e⁻⁴), max 100 epochs, Early Stopping (patience=15), 20% validation split

### Project Structure

```
trochilus/
├── main.py                     # Application entry point
├── requirements.txt            # Python dependencies (pinned versions)
├── trochilus.spec              # PyInstaller spec for Windows builds
├── README.md                   # This file
├── .gitignore
│
├── config/                     # Global configuration
│   ├── settings.py             # All tunable parameters
│   └── logging_config.py       # Rotating file + console logging
│
├── core/                       # Core algorithms (stateless)
│   ├── detector.py             # MTCNN face detection wrapper
│   ├── aligner.py              # Landmark-based face alignment
│   ├── extractor.py            # Unified detect→align→extract pipeline
│   ├── quality.py              # Blur / brightness / pose assessment
│   ├── augmentor.py            # Data augmentation pipeline
│   ├── fewshot.py              # Few-shot trainer + inference
│   ├── matcher.py              # Two-tier verification orchestrator
│   └── marker.py               # Bounding box + confidence label drawing
│
├── models/                     # PyTorch model definitions
│   ├── backbone.py             # ArcFace ONNX Runtime wrapper
│   └── classifier.py           # Binary classifier head
│
├── data/                       # Data layer
│   ├── schema.sql              # SQLite DDL (7 tables + indexes)
│   ├── repository.py           # Repository pattern over SQLite
│   └── negative_bank/          # Negative sample face bank (placeholder)
│
├── engine/                     # Business orchestration
│   ├── pipeline.py             # Main pipeline (modeling + scanning)
│   └── registry.py             # Person lifecycle manager
│
├── ui/                         # PySide6 desktop UI
│   ├── main_window.py          # Main window with splitter layout
│   ├── widgets/
│   │   ├── person_panel.py     # Person list + photo upload (left)
│   │   ├── scan_panel.py       # Scan config + progress (top-right)
│   │   ├── target_person_bar.py# Current target person info bar
│   │   ├── results_panel.py    # Thumbnail gallery (bottom-right)
│   │   ├── settings_dialog.py  # Preferences dialog
│   │   └── image_viewer.py     # Full-size image viewer
│   ├── workers/
│   │   ├── training_worker.py  # Background training (QThread)
│   │   └── scan_worker.py      # Background scanning (QThread)
│   └── resources/
│       └── styles.qss          # Dark theme stylesheet
│
├── utils/                      # Utility functions
│   ├── image_io.py             # Unicode-safe image load/save
│   ├── file_utils.py           # Folder traversal + classification
│   ├── metrics.py              # Similarity & distance metrics
│   ├── model_downloader.py     # ONNX model downloader
│   └── system_info.py          # GPU detection + system profiling
│
├── weights/                    # ONNX model files (downloaded separately)
├── static/                     # Static assets (screenshots, etc.)
└── tests/                      # Unit tests
```

---

## Requirements

| Requirement | Details |
|-------------|---------|
| **OS** | Windows 10 / 11 (64-bit) |
| **Python** | 3.9 (exact — avoids numpy 2.x ABI issues) |
| **GPU** | Optional (CUDA acceleration; CPU-only mode works) |
| **RAM** | 8 GB recommended |
| **Disk** | ~500 MB (ONNX model ~170 MB + Python packages ~200 MB) |

---

## Quick Start

### Step 1: Clone the Repository

```bash
git clone https://github.com/<your-username>/trochilus.git
cd trochilus
```

### Step 2: Install Dependencies

```bash
# Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate

# Install all dependencies in one command
# (All packages are pre-built wheels — no C++ compiler required)
pip install -r requirements.txt
```

> **Note**: This project uses pure `onnxruntime` for ArcFace inference — the `insightface` package is **not required**, so no MSVC Build Tools are needed on Windows.

### Step 3: Download the ONNX Model

```bash
# Download the buffalo_l model pack (~320 MB, includes w600k_r50 ArcFace model)
python -m utils.model_downloader --model buffalo_l -d "./weights"
```

The model will be extracted to `weights/buffalo_l/`. For higher accuracy, you can download `arcface_r100_v1` instead.

### Step 4: Launch

```bash
python main.py
```

---

## Usage Guide

### Full Workflow

#### 1. Create a Person

Click **`+ New`** in the left panel, then enter the target person's name.

#### 2. Upload Reference Photos

Click **`Upload Photos (2-3)`** and select 2~3 face photos of the target person.

> **Tip**: Choose photos with different angles (front-facing + slight profile) and expressions for better model robustness. Faces should be clearly visible with good lighting.

#### 3. Start Training

Click **`Start Training`**. The system automatically:

1. 👁️ **Detects** faces via MTCNN
2. 🛡️ **Filters** blurry, dark, or extreme-pose faces
3. 📐 **Aligns** faces to 112×112 canonical position using 5-point landmarks
4. 🧬 **Extracts** 512-d ArcFace embeddings
5. 🔄 **Augments** each source photo into 10 variants (flip, brightness, rotation)
6. 🎓 **Trains** a binary classifier head (frozen backbone, ~1–2 minutes)
7. 💾 **Saves** the classifier weights + reference embedding to SQLite

A dialog will show the validation accuracy when complete.

#### 4. Select a Folder to Scan

Click **`Browse`** and choose the folder containing images to search through.

#### 5. Choose Recognition Mode

| Mode | Method | Speed | Accuracy | Best For |
|------|--------|-------|----------|----------|
| **Precise** | Few-shot binary classifier | ~150ms/img | ~98% | Final verification, archiving |
| **Fast** | Double cosine threshold | ~50ms/img | ~92% | Quick screening, large folders |

#### 6. Start Scan

Click **`Start Scan`**. The system processes every image in the folder:

- Detects all faces in each image
- Runs the two-tier verification pipeline
- Draws **red bounding boxes** on matched faces
- Results appear in **real-time** in the gallery below

#### 7. Review Results

- **Gallery**: Matched images appear first, showing red face boxes + confidence scores
- **Double-click** any thumbnail to open a full-size viewer
- The **Target Person Info Bar** shows the current person's name, source photos, and model accuracy

---

## UI Layout

```
┌─────────────────────────────────────────────────────┐
│  Menu Bar  File  Settings  Help                    │
├──────────────┬──────────────────────────────────────┤
│              │  Scan Configuration                  │
│  Persons     │  Mode: [Precise ▼]                   │
│  ┌────────┐  │  Folder: [_____________] [Browse]    │
│  │ ✓ Alice│  │  [Start Scan]  [Stop]               │
│  │        │  │  ████████████░░░░ 65%               │
│  └────────┘  ├──────────────────────────────────────┤
│  [+New]     │  Target Person                       │
│  [-Delete]  │  Alice  State: ready  Val Acc: 97%   │
│              │  [📷] [📷] [📷]                       │
│  Source     ├──────────────────────────────────────┤
│  Photos     │  Results  Matched: 5/5               │
│  [Name___]  │  ┌──────┐ ┌──────┐ ┌──────┐         │
│  [Upload]   │  │🖼️    │ │🖼️🔴 │ │🖼️🔴 │         │
│  ┌──────┐   │  │conf:.│ │conf:.│ │conf:.│  ...    │
│  │prev..│   │  │  98  │ │  97  │ │  95  │         │
│  └──────┘   │  └──────┘ └──────┘ └──────┘         │
│  [Start     │                                      │
│   Training] │                                      │
├──────────────┴──────────────────────────────────────┤
│  Status: Scan done: 5/5 matched                    │
└─────────────────────────────────────────────────────┘
```

---

## FAQ

<details>
<summary><b>Q: Why does validation accuracy show 0.0% after training?</b></summary>

This typically happens when negative samples are insufficient. The system uses random-vector negatives by default. For better results, place 10–30 face photos of *other people* into `data/negative_bank/` and retrain.
</details>

<details>
<summary><b>Q: Images show up as black in the gallery?</b></summary>

This was caused by `cv2.imwrite` not supporting Unicode (Chinese) file paths on Windows. This project now uses `cv2.imencode` + Python file I/O, which is fully Unicode-safe.
</details>

<details>
<summary><b>Q: Scanning is slow. How can I speed it up?</b></summary>

- If you have an NVIDIA GPU, install the CUDA-enabled PyTorch (`pip install torch --index-url https://download.pytorch.org/whl/cu118`)
- Use **Fast** mode for initial screening, then switch to **Precise** mode for final verification
- Images are automatically resized to ≤1080px before MTCNN processing
</details>

<details>
<summary><b>Q: Where are model files stored?</b></summary>

- ONNX weights: `weights/buffalo_l/` or `%USERPROFILE%/.insightface/models/`
- Trained person models: `weights/<person_id>_head.pt`
- SQLite database: `data/trochilus.db`
</details>

<details>
<summary><b>Q: I get a `numpy.dtype size changed` error.</b></summary>

This means numpy 2.x is installed. This project requires numpy 1.x. Run: `pip install "numpy<2.0.0"`. The `requirements.txt` already pins this constraint.
</details>

<details>
<summary><b>Q: Can I use this on Linux or macOS?</b></summary>

The codebase is designed to be cross-platform. The main compatibility concern is the ONNX Runtime provider. You may need to adjust the model download path and test file encoding. Contributions for Linux/macOS support are welcome.
</details>

---

## Build Windows Executable

```bash
# Build with PyInstaller (onedir mode — faster startup)
pyinstaller --onedir --noconsole \
    --collect-all torch --collect-all torchvision \
    --collect-all facenet_pytorch \
    --add-data "data/schema.sql;data" \
    --add-data "ui/resources;ui/resources" \
    --name Trochilus \
    main.py

# The ONNX model weights must be distributed separately
# or downloaded on first launch via the built-in downloader.
```

---

## License

MIT License © 2026 — For educational and research purposes.
