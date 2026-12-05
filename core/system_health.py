"""
System health checks and diagnostic report generation.
"""

import gc
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generator, List, Optional

import psutil
import torch

if TYPE_CHECKING:
    from core.config import Config
    from core.logger import AppLogger


def check_environment() -> List[str]:
    """Checks the basic Python and PyTorch/CUDA environment."""
    report = ["\n[SECTION 1: System & Environment]"]
    try:
        report.append(
            f"  - Python Version: OK ({sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro})"
        )
    except Exception as e:
        report.append(f"  - Python Version: FAILED ({e})")

    try:
        report.append(f"  - PyTorch Version: OK ({torch.__version__})")
        if torch.cuda.is_available():
            report.append(f"  - CUDA: OK (Version: {torch.version.cuda}, GPU: {torch.cuda.get_device_name(0)})")
        else:
            report.append("  - CUDA: NOT AVAILABLE (Running in CPU mode)")
    except Exception as e:
        report.append(f"  - PyTorch/CUDA Check: FAILED ({e})")
    return report


def check_dependencies() -> List[str]:
    """Checks for the presence of core dependencies."""
    report = ["\n[SECTION 2: Core Dependencies]"]
    for dep in ["cv2", "gradio", "imagehash", "mediapipe", "sam3"]:
        try:
            __import__(dep.split(".")[0])
            report.append(f"  - {dep}: OK")
        except ImportError:
            report.append(f"  - {dep}: FAILED (Not Installed)")
    return report


def check_paths_and_assets(config: Any) -> List[str]:
    """Checks for required paths and assets."""
    report = ["\n[SECTION 3: Paths & Assets]"]

    # Check ExifTool
    exiftool_path = shutil.which("exiftool")
    if exiftool_path:
        try:
            ver = subprocess.run([exiftool_path, "-ver"], capture_output=True, text=True).stdout.strip()
            report.append(f"  - ExifTool: OK (Version: {ver})")
        except Exception:
            report.append(f"  - ExifTool: FOUND but check failed (Path: {exiftool_path})")
    else:
        report.append("  - ExifTool: FAILED (Not Found - Required for Photo Mode)")

    paths = {
        "Models Directory": Path(config.models_dir),
    }

    for name, path in paths.items():
        report.append(f"  - {name}: {'OK' if path.exists() else 'FAILED'} (Path: {path})")
    return report


def generate_full_diagnostic_report(
    config: Any,
    logger: Any = None,
    progress_queue: Any = None,
    cancel_event: Any = None,
    thumbnail_manager: Any = None,
    cuda_available: bool = False,
) -> Generator[str, None, None]:
    """Generates a full diagnostic report as a generator."""
    report = ["\n\n--- System Diagnostics Report ---"]
    report.extend(check_environment())
    report.extend(check_dependencies())
    report.extend(check_paths_and_assets(config))

    yield "\n".join(report)


class MemoryWatchdog:
    """Background thread that monitors memory usage and logs critical warnings."""

    def __init__(self, config: "Config", logger: "AppLogger"):
        self.config = config
        self.logger = logger
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def start(self):
        if not self.config.monitoring_memory_watchdog_enabled:
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.logger.info("Memory watchdog started.", component="monitor")

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=1.0)

    def _run(self):
        import time

        while not self.stop_event.is_set():
            # Check RAM
            mem = psutil.virtual_memory()
            ram_used_mb = (mem.total - mem.available) / 1024 / 1024
            if ram_used_mb > self.config.monitoring_memory_critical_threshold_mb:
                self.logger.critical(
                    f"CRITICAL: System RAM usage ({ram_used_mb:.0f}MB) exceeded threshold ({self.config.monitoring_memory_critical_threshold_mb}MB)!",
                    component="monitor",
                )
                gc.collect()
            elif ram_used_mb > self.config.monitoring_memory_warning_threshold_mb:
                self.logger.warning(f"High system RAM usage: {ram_used_mb:.0f}MB", component="monitor")

            # Check GPU VRAM
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    vram_used_mb = torch.cuda.memory_reserved(i) / 1024 / 1024
                    if vram_used_mb > self.config.monitoring_gpu_memory_critical_threshold_mb:
                        self.logger.critical(
                            f"CRITICAL: GPU {i} VRAM usage ({vram_used_mb:.0f}MB) exceeded threshold ({self.config.monitoring_gpu_memory_critical_threshold_mb}MB)!",
                            component="monitor",
                        )
                        torch.cuda.empty_cache()

            time.sleep(5.0)
