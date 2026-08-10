"""
Trochilus — File System Utilities
Batch folder traversal, file classification, and results export.
"""
from __future__ import annotations
import logging
import shutil
from pathlib import Path

from config.settings import SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# File Scanning
# ------------------------------------------------------------------


def scan_images(
    folder: str | Path, recursive: bool = True
) -> list[Path]:
    """
    Recursively find all supported image files in a folder.

    Args:
        folder: Root folder path.
        recursive: Whether to scan subdirectories.

    Returns:
        Sorted list of absolute Path objects.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    images = []
    for ext in SUPPORTED_EXTENSIONS:
        pattern = f"**/*{ext}" if recursive else f"*{ext}"
        images.extend(folder.glob(pattern))
        # Also check uppercase
        pattern_upper = f"**/*{ext.upper()}" if recursive else f"*{ext.upper()}"
        images.extend(folder.glob(pattern_upper))

    # Deduplicate and sort
    seen = set()
    unique = []
    for p in images:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    unique.sort()

    logger.info("Found %d supported images in %s", len(unique), folder)
    return unique


# ------------------------------------------------------------------
# File Classification & Export
# ------------------------------------------------------------------


def classify_and_copy(
    results: list[dict],
    output_dir: str | Path,
    source_folder: str | Path | None = None,
) -> dict:
    """
    Organize scan results into output directories (no CSV).

    Directory layout:
        output_dir/
        ├── matched/          # Marked images with red face boxes
        └── unmatched/        # Original unmatched images
    """
    output_dir = Path(output_dir)
    matched_dir = output_dir / "matched"
    unmatched_dir = output_dir / "unmatched"
    matched_dir.mkdir(parents=True, exist_ok=True)
    unmatched_dir.mkdir(parents=True, exist_ok=True)

    matched_count = 0
    unmatched_count = 0

    for r in results:
        image_path = Path(r["image_path"])
        is_matched = r.get("is_matched", False)
        marked_path = r.get("marked_path")

        if is_matched:
            matched_count += 1
            if marked_path and Path(marked_path).exists():
                dest = matched_dir / Path(marked_path).name
                shutil.copy2(marked_path, dest)
        else:
            unmatched_count += 1
            if source_folder:
                src = Path(source_folder) / image_path.name
                if not src.exists():
                    src = image_path
            else:
                src = image_path
            if src.exists():
                dest = unmatched_dir / image_path.name
                shutil.copy2(src, dest)

    logger.info("Classification: %d matched, %d unmatched", matched_count, unmatched_count)
    return {
        "total": len(results),
        "matched_count": matched_count,
        "unmatched_count": unmatched_count,
    }


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it doesn't exist, return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
