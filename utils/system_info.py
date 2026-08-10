"""
Trochilus — System Information Utilities
GPU detection, platform checks, and hardware profiling.
"""
from __future__ import annotations
import logging
import platform
import shutil
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SystemInfo:
    """Summary of the runtime environment."""

    platform: str
    python_version: str
    cpu_count: int
    total_ram_gb: float
    gpu_available: bool
    gpu_name: str | None
    gpu_memory_gb: float | None
    cuda_version: str | None
    torch_version: str | None


def get_system_info() -> SystemInfo:
    """
    Collect and return system/environment information.

    Returns:
        SystemInfo dataclass with all detected hardware info.
    """
    import torch

    gpu_available = torch.cuda.is_available()
    gpu_name = None
    gpu_mem = None
    cuda_ver = None

    if gpu_available:
        gpu_name = torch.cuda.get_device_name(0)
        try:
            gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
        except Exception:
            gpu_mem = None
        cuda_ver = torch.version.cuda

    # RAM
    try:
        total_ram = _get_total_ram_gb()
    except Exception:
        total_ram = 0.0

    return SystemInfo(
        platform=platform.system(),
        python_version=platform.python_version(),
        cpu_count=os_cpu_count(),
        total_ram_gb=total_ram,
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        gpu_memory_gb=gpu_mem,
        cuda_version=cuda_ver,
        torch_version=torch.__version__,
    )


def os_cpu_count() -> int:
    """Return logical CPU count."""
    import os
    return os.cpu_count() or 1


def get_optimal_device() -> str:
    """Return the best available device: 'cuda' or 'cpu'."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def log_system_info() -> None:
    """Log system info at INFO level for diagnostics."""
    info = get_system_info()
    logger.info("System Info:")
    logger.info("  Platform:       %s", info.platform)
    logger.info("  Python:         %s", info.python_version)
    logger.info("  PyTorch:        %s", info.torch_version)
    logger.info("  CPU cores:      %d", info.cpu_count)
    logger.info("  RAM:            %.1f GB", info.total_ram_gb)
    logger.info("  GPU available:  %s", info.gpu_available)
    if info.gpu_available:
        logger.info("  GPU:            %s (%.1f GB)", info.gpu_name, info.gpu_memory_gb or 0)
        logger.info("  CUDA:           %s", info.cuda_version)


def limit_gpu_memory(fraction: float = 0.8) -> None:
    """
    Limit PyTorch GPU memory usage to a fraction of total.

    Args:
        fraction: Fraction of GPU memory to use (0.0 - 1.0).

    Note:
        Must be called BEFORE any CUDA tensor allocation.
    """
    import torch

    if not torch.cuda.is_available():
        return

    try:
        torch.cuda.set_per_process_memory_fraction(fraction)
        logger.info("GPU memory fraction set to %.2f", fraction)
    except Exception as exc:
        logger.warning("Could not set GPU memory fraction: %s", exc)


# ------------------------------------------------------------------
# Internal
# ------------------------------------------------------------------


def _get_total_ram_gb() -> float:
    """Get total system RAM in GB."""
    try:
        total_bytes = shutil.disk_usage("/").total  # Not RAM — fix:
    except Exception:
        pass

    # Use psutil if available (optional dep)
    try:
        import psutil
        return psutil.virtual_memory().total / (1024**3)
    except ImportError:
        pass

    # Windows-specific fallback
    if platform.system() == "Windows":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            c_ulonglong = ctypes.c_ulonglong

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", c_ulonglong),
                    ("ullAvailPhys", c_ulonglong),
                    ("ullTotalPageFile", c_ulonglong),
                    ("ullAvailPageFile", c_ulonglong),
                    ("ullTotalVirtual", c_ulonglong),
                    ("ullAvailVirtual", c_ulonglong),
                    ("ullAvailExtendedVirtual", c_ulonglong),
                ]

            mem_info = MEMORYSTATUSEX()
            mem_info.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            kernel32.GlobalMemoryStatusEx(ctypes.byref(mem_info))
            return mem_info.ullTotalPhys / (1024**3)
        except Exception:
            pass

    return 0.0
