"""GPU / VRAM management utilities.

Central place for device detection, VRAM monitoring, and the critical
synchronization pattern needed to avoid watchdog timeouts on NVIDIA GPUs.
"""

from __future__ import annotations

import gc
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# VRAM reporting
# ---------------------------------------------------------------------------

@dataclass
class VRAMReport:
    """Snapshot of GPU memory state."""
    total_gb: float
    allocated_gb: float
    reserved_gb: float
    free_gb: float

    def __str__(self) -> str:
        return (
            f"VRAM: {self.allocated_gb:.2f}/{self.total_gb:.2f} GB allocated, "
            f"{self.reserved_gb:.2f} GB reserved, {self.free_gb:.2f} GB free"
        )


def vram_report(device_idx: int = 0) -> Optional[VRAMReport]:
    """Return current VRAM stats, or None if no GPU available."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(device_idx)
        total = props.total_memory / (1024**3)  # CRITICAL: .total_memory not .total_mem
        alloc = torch.cuda.memory_allocated(device_idx) / (1024**3)
        reserved = torch.cuda.memory_reserved(device_idx) / (1024**3)
        return VRAMReport(
            total_gb=total,
            allocated_gb=alloc,
            reserved_gb=reserved,
            free_gb=total - reserved,
        )
    except (ImportError, RuntimeError):
        return None


def gc_gpu() -> None:
    """Aggressive GPU garbage collection: delete cache + Python GC."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# VRAM guard — ensures models are unloaded after use
# ---------------------------------------------------------------------------

@contextmanager
def vram_guard(step_name: str = "step", max_vram_gb: Optional[float] = None):
    """Context manager that logs VRAM before/after and runs gc_gpu on exit.

    Also checks pre-entry VRAM against max_vram_gb and warns if tight.

    Usage
    -----
    >>> with vram_guard("SynthSeg segmentation", max_vram_gb=8.0):
    ...     model = load_model()
    ...     result = model(data)
    ...     del model  # explicit delete inside is best practice
    # gc_gpu() called automatically on exit
    """
    report_before = vram_report()
    if report_before:
        logger.info(f"[{step_name}] VRAM before: {report_before}")
        if max_vram_gb and report_before.free_gb < 2.0:
            logger.warning(
                f"[{step_name}] Only {report_before.free_gb:.1f} GB VRAM free "
                f"— may OOM. Consider reducing batch size or freeing models."
            )
    try:
        yield
    finally:
        gc_gpu()
        report_after = vram_report()
        if report_after:
            logger.info(f"[{step_name}] VRAM after cleanup: {report_after}")


# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------

def get_device(preferred: str = "cuda") -> str:
    """Return the best available device string.

    Parameters
    ----------
    preferred : str
        Desired device. Falls back to CPU if unavailable.

    Returns
    -------
    str
        Device string usable by torch and subprocess commands.
    """
    if preferred == "cpu":
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            return preferred if preferred.startswith("cuda") else "cuda"
    except ImportError:
        pass
    logger.info("CUDA not available, falling back to CPU")
    return "cpu"


def torch_sync(device_idx: int = 0) -> None:
    """Explicit CUDA synchronize — CRITICAL for avoiding GPU watchdog timeouts.

    On X570 / NVIDIA systems, tight loops of torch.sparse.mm without
    synchronize() cause PCIe hang. Insert every 4-12 kernel launches.
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize(device_idx)
    except (ImportError, RuntimeError):
        pass
