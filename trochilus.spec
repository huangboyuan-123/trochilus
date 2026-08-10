# -*- mode: python ; coding: utf-8 -*-
# ============================================================
# Trochilus — PyInstaller Spec File
# Build: pyinstaller trochilus.spec
# ============================================================

import sys
from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).parent if '__file__' in dir() else Path('.')

# --- Analysis ---
a = Analysis(
    ['main.py'],
    pathex=[str(BASE_DIR)],
    binaries=[],
    datas=[
        # UI resources
        ('ui/resources/', 'ui/resources'),
        # Database schema
        ('data/schema.sql', 'data'),
        # Negative sample bank (placeholder)
        ('data/negative_bank/.gitkeep', 'data/negative_bank'),
    ],
    hiddenimports=[
        # Core
        'torch', 'torchvision', 'cv2', 'numpy', 'numpy.core._methods',
        'PIL', 'PIL.Image',
        # Face
        'facenet_pytorch', 'facenet_pytorch.models',
        'insightface', 'insightface.model_zoo', 'insightface.utils',
        'insightface.data',
        # ONNX
        'onnx', 'onnxruntime',
        # Augmentation
        'albumentations', 'albumentations.core',
        # UI
        'PySide6', 'PySide6.QtCore', 'PySide6.QtGui', 'PySide6.QtWidgets',
        # Utilities
        'scipy', 'scipy.spatial', 'scipy.spatial.distance',
        'tqdm',
        # Standard library additions
        'json', 'csv', 'uuid', 'logging', 'pathlib',
        'config', 'config.settings', 'config.logging_config',
        'core', 'core.detector', 'core.aligner', 'core.extractor',
        'core.quality', 'core.augmentor', 'core.fewshot', 'core.matcher',
        'core.marker',
        'models', 'models.backbone', 'models.classifier',
        'data', 'data.repository',
        'engine', 'engine.pipeline', 'engine.registry', 'engine.scan',
        'engine.classifier',
        'ui', 'ui.main_window',
        'ui.widgets', 'ui.widgets.person_panel', 'ui.widgets.scan_panel',
        'ui.widgets.results_panel', 'ui.widgets.progress_widget',
        'ui.widgets.settings_dialog', 'ui.widgets.image_viewer',
        'ui.workers', 'ui.workers.training_worker', 'ui.workers.scan_worker',
        'utils', 'utils.image_io', 'utils.file_utils', 'utils.metrics',
        'utils.system_info', 'utils.model_downloader',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Heavy packages not needed at runtime
        'matplotlib', 'jupyter', 'notebook', 'IPython',
        'tkinter', 'unittest', 'distutils', 'setuptools',
        'pytest', 'pip',
    ],
    noarchive=False,
)

# --- PYZ bundle ---
pyz = PYZ(a.pure, a.zipped_data)

# --- EXE ---
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='Trochilus',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,                     # Windows GUI: no console window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,                         # Set to 'ui/resources/icons/app.ico' if available
)

# --- Collect additional PyTorch/TorchVision DLLs ---
# For torch and torchvision, use --collect-all in CLI or add via hooks:
#   pyinstaller --onedir --noconsole --collect-all torch --collect-all torchvision main.py
