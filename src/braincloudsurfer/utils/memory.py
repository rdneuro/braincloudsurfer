"""RAM management and batch scheduling utilities.

Provides functions to estimate per-subject memory cost and schedule batches
of subjects so that the pipeline never exceeds the user's RAM limit.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import psutil

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# RAM monitoring
# ---------------------------------------------------------------------------

@dataclass
class RAMReport:
    total_gb: float
    available_gb: float
    used_gb: float
    percent_used: float

    def __str__(self) -> str:
        return (
            f"RAM: {self.used_gb:.1f}/{self.total_gb:.1f} GB "
            f"({self.percent_used:.0f}% used), {self.available_gb:.1f} GB free"
        )


def ram_report() -> RAMReport:
    """Snapshot of current system RAM usage."""
    vm = psutil.virtual_memory()
    return RAMReport(
        total_gb=vm.total / (1024**3),
        available_gb=vm.available / (1024**3),
        used_gb=vm.used / (1024**3),
        percent_used=vm.percent,
    )


# ---------------------------------------------------------------------------
# Batch scheduling
# ---------------------------------------------------------------------------

# Empirical per-subject RAM cost for each pipeline step (in GB).
# These are conservative upper bounds measured on 1mm isotropic T1w.
STEP_RAM_COST_GB = {
    "bias_correction": 1.5,
    "brain_extraction": 2.0,
    "registration": 3.0,
    "segmentation": 2.5,
    "pointcloud_generation": 4.0,   # marching cubes + mesh cleanup
    "parcellation": 1.0,
    "feature_extraction": 3.0,      # eigenpairs + descriptors
    "output_serialization": 0.5,
}

PEAK_SINGLE_SUBJECT_RAM_GB = max(STEP_RAM_COST_GB.values())
TOTAL_PIPELINE_RAM_GB = sum(STEP_RAM_COST_GB.values())


def compute_batch_size(
    n_subjects: int,
    max_ram_gb: float,
    n_parallel: int = 1,
    safety_margin: float = 0.85,
) -> int:
    """Compute how many subjects can run in parallel without exceeding RAM.

    The pipeline processes subjects *sequentially* through GPU steps (one at a
    time) but can parallelize CPU-heavy steps (marching cubes, eigenpairs).
    This function determines the maximum CPU parallelism.

    Parameters
    ----------
    n_subjects : int
        Total subjects to process.
    max_ram_gb : float
        Maximum RAM budget.
    n_parallel : int
        User-requested parallelism (upper bound).
    safety_margin : float
        Fraction of max_ram_gb to actually use (default 85%).

    Returns
    -------
    int
        Safe batch size (always >= 1).
    """
    usable_gb = max_ram_gb * safety_margin
    # Each parallel worker needs peak RAM for the most expensive single step
    max_workers = max(1, int(usable_gb / PEAK_SINGLE_SUBJECT_RAM_GB))
    batch = min(max_workers, n_parallel, n_subjects)
    logger.info(
        f"Batch scheduler: {usable_gb:.1f} GB usable RAM → "
        f"{max_workers} max workers → batch_size={batch} "
        f"(requested n_parallel={n_parallel}, n_subjects={n_subjects})"
    )
    return batch


def check_ram_pressure(threshold_percent: float = 90.0) -> bool:
    """Return True if system RAM usage exceeds threshold."""
    report = ram_report()
    if report.percent_used > threshold_percent:
        logger.warning(
            f"RAM pressure: {report.percent_used:.0f}% used "
            f"(threshold={threshold_percent:.0f}%). Consider reducing batch size."
        )
        return True
    return False
