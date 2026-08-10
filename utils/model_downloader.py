"""
Trochilus — Model Downloader Utility
Downloads ArcFace ONNX models for offline use.

Model download URLs:
  buffalo_l (recommended, ~320 MB):
    https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
    Contains: w600k_r50.onnx (ArcFace R50, 512d) + det_10g.onnx (RetinaFace detector)

  arcface_r100_v1 (~300 MB):
    https://github.com/deepinsight/insightface/releases/download/v0.7/arcface_r100_v1.zip
    Contains: arcface_r100_v1.onnx (ArcFace R100, 512d, higher accuracy)

Usage:
    python -m utils.model_downloader              # Download buffalo_l
    python -m utils.model_downloader --r100       # Download arcface_r100_v1
    python -m utils.model_downloader --model-dir ./Models  # Custom output dir
"""
from __future__ import annotations
import logging
import os
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

logger = logging.getLogger(__name__)

# Model download URLs
MODEL_URLS = {
    "buffalo_l": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
    "arcface_r100_v1": "https://github.com/deepinsight/insightface/releases/download/v0.7/arcface_r100_v1.zip",
}

DEFAULT_MODEL_DIR = Path.home() / ".insightface" / "models"


class ModelDownloader:
    """
    Downloads and extracts ArcFace ONNX model files.

    Usage:
        downloader = ModelDownloader()
        downloader.download("buffalo_l", progress_callback=print)
    """

    def __init__(self, output_dir: str | Path | None = None):
        self._output_dir = Path(output_dir) if output_dir else DEFAULT_MODEL_DIR
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def download(
        self,
        model_name: str = "buffalo_l",
        progress_callback=None,
    ) -> bool:
        """
        Download and extract a model pack.

        Args:
            model_name: 'buffalo_l' or 'arcface_r100_v1'.
            progress_callback: Optional callable(percent, message).

        Returns:
            True on success.
        """
        url = MODEL_URLS.get(model_name)
        if url is None:
            raise ValueError(f"Unknown model: {model_name}. Choose from: {list(MODEL_URLS)}")

        zip_path = self._output_dir / f"{model_name}.zip"
        extract_dir = self._output_dir / model_name

        try:
            # Download
            if progress_callback:
                progress_callback(0, f"Downloading {model_name}...")

            self._download_file(url, zip_path, progress_callback)

            # Extract
            if progress_callback:
                progress_callback(95, "Extracting...")

            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)

            # Clean up zip
            zip_path.unlink()

            # List extracted .onnx files
            onnx_files = list(extract_dir.glob("*.onnx"))
            if progress_callback:
                progress_callback(100, f"Done! Found {len(onnx_files)} ONNX model(s).")

            logger.info("Model downloaded to %s", extract_dir)
            logger.info("ONNX files: %s", [f.name for f in onnx_files])
            return True

        except Exception as exc:
            logger.error("Download failed: %s", exc)
            if zip_path.exists():
                zip_path.unlink()
            return False

    def check_models(self) -> dict[str, bool]:
        """
        Check which model packs are present.

        Returns:
            Dict mapping model_name → bool.
        """
        status = {}
        for name in MODEL_URLS:
            model_dir = self._output_dir / name
            has_onnx = model_dir.exists() and any(model_dir.glob("*.onnx"))
            # Also check flat directory
            if not has_onnx:
                has_onnx = any(self._output_dir.glob("*.onnx"))
            status[name] = has_onnx
        return status

    @staticmethod
    def _download_file(url: str, dest: Path, progress_callback=None) -> None:
        """Download a file with optional progress reporting."""

        def _report(block_num, block_size, total_size):
            if progress_callback and total_size > 0:
                pct = min(90, int(100 * block_num * block_size / total_size))
                mb_done = block_num * block_size / (1024 * 1024)
                mb_total = total_size / (1024 * 1024)
                progress_callback(pct, f"Downloading... {mb_done:.0f}/{mb_total:.0f} MB")

        urlretrieve(url, dest, reporthook=_report)


# ------------------------------------------------------------------
# CLI Entry Point
# ------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download Trochilus ONNX models")
    parser.add_argument(
        "--model", "-m",
        choices=list(MODEL_URLS),
        default="buffalo_l",
        help="Model pack to download (default: buffalo_l)",
    )
    parser.add_argument(
        "--model-dir", "-d",
        type=str,
        default=None,
        help=f"Output directory (default: {DEFAULT_MODEL_DIR})",
    )
    args = parser.parse_args()

    print(f"Downloading {args.model}...")
    print(f"Output directory: {args.model_dir or DEFAULT_MODEL_DIR}")
    print()

    downloader = ModelDownloader(output_dir=args.model_dir)
    success = downloader.download(
        args.model,
        progress_callback=lambda pct, msg: print(f"  [{pct:3d}%] {msg}"),
    )

    if success:
        print("\nModel download complete!")
        print(f"Models saved to: {args.model_dir or DEFAULT_MODEL_DIR}")
    else:
        print("\nDownload failed. Please check your internet connection.")
        sys.exit(1)
