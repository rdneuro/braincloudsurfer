"""Step 2: Brain extraction (skull stripping).

Routes to SynthStrip (contrast-agnostic, default), HD-BET (pathology-robust),
or deepbet (fastest, T1 only). Produces a brain-extracted volume and a binary mask.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..config import BCSConfig, ExtractionMethod
from ..utils.gpu import gc_gpu, vram_guard
from ..utils.io_utils import load_nifti, save_nifti

logger = logging.getLogger(__name__)

STEP_NAME = "brain_extraction"


def run(subject: dict, config: BCSConfig) -> dict:
    """Extract brain tissue from the bias-corrected volume.

    Parameters
    ----------
    subject : dict
        Must contain 'corrected_path' and 'subject_id'.
    config : BCSConfig

    Returns
    -------
    dict
        Updated with 'brain_path' and 'mask_path'.
    """
    out_dir = config.subject_output_dir(subject["subject_id"])
    brain_path = out_dir / f"{subject['subject_id']}_desc-brain_anat.nii.gz"
    mask_path = out_dir / f"{subject['subject_id']}_desc-brain_mask.nii.gz"

    if config.resume and brain_path.exists() and mask_path.exists():
        logger.info(f"[{STEP_NAME}] SKIP {subject['subject_id']}")
        subject["brain_path"] = brain_path
        subject["mask_path"] = mask_path
        return subject

    method = _resolve_method(config.extraction_method, subject.get("contrast"))
    input_path = subject["corrected_path"]
    logger.info(f"[{STEP_NAME}] {subject['subject_id']}: method={method.value}")

    if method == ExtractionMethod.SYNTHSTRIP:
        _run_synthstrip(input_path, brain_path, mask_path, config.device)
    elif method == ExtractionMethod.HDBET:
        _run_hdbet(input_path, brain_path, mask_path, config.device)
    elif method == ExtractionMethod.DEEPBET:
        _run_deepbet(input_path, brain_path, mask_path, config.device)
    else:
        raise ValueError(f"Unknown extraction method: {method}")

    subject["brain_path"] = brain_path
    subject["mask_path"] = mask_path
    return subject


def _resolve_method(method: ExtractionMethod, contrast: str | None) -> ExtractionMethod:
    if method != ExtractionMethod.AUTO:
        return method
    # SynthStrip is the default (contrast-agnostic, solid accuracy)
    # Fall back to HD-BET if SynthStrip is not installed
    if shutil.which("mri_synthstrip"):
        return ExtractionMethod.SYNTHSTRIP
    return ExtractionMethod.HDBET


# ---------------------------------------------------------------------------
# SynthStrip (contrast-agnostic, FreeSurfer)
# ---------------------------------------------------------------------------

def _run_synthstrip(
    input_path: Path, brain_path: Path, mask_path: Path, device: str,
) -> None:
    """Run FreeSurfer SynthStrip for contrast-agnostic skull stripping."""
    cmd = [
        "mri_synthstrip",
        "-i", str(input_path),
        "-o", str(brain_path),
        "-m", str(mask_path),
    ]
    if device.startswith("cuda"):
        cmd.append("--gpu")

    logger.info(f"[{STEP_NAME}] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    if result.returncode != 0:
        logger.error(f"SynthStrip failed:\n{result.stderr}")
        raise RuntimeError(f"SynthStrip failed with code {result.returncode}")

    logger.info(f"[{STEP_NAME}] SynthStrip complete → {brain_path}")


# ---------------------------------------------------------------------------
# HD-BET (pathology-robust, nnU-Net based)
# ---------------------------------------------------------------------------

def _run_hdbet(
    input_path: Path, brain_path: Path, mask_path: Path, device: str,
) -> None:
    """Run HD-BET brain extraction."""
    with vram_guard(STEP_NAME):
        try:
            from HD_BET.run import run_hd_bet
        except ImportError:
            raise ImportError(
                "HD-BET not installed. Install with: pip install hd-bet"
            )

        mode = "accurate" if device.startswith("cuda") else "fast"
        gpu_id = 0
        if ":" in device:
            gpu_id = int(device.split(":")[1])

        # HD-BET writes brain + mask to output directory
        run_hd_bet(
            str(input_path),
            str(brain_path),
            mode=mode,
            device=gpu_id if device.startswith("cuda") else "cpu",
            postprocess=True,
            do_tta=True,       # test-time augmentation (5 models)
            keep_mask=True,
            overwrite=True,
        )

        # HD-BET names mask as *_mask.nii.gz next to the brain output
        hdbet_mask = brain_path.parent / brain_path.name.replace(".nii.gz", "_mask.nii.gz")
        if hdbet_mask.exists() and hdbet_mask != mask_path:
            hdbet_mask.rename(mask_path)

        gc_gpu()
        logger.info(f"[{STEP_NAME}] HD-BET complete → {brain_path}")


# ---------------------------------------------------------------------------
# deepbet (fastest, T1 only)
# ---------------------------------------------------------------------------

def _run_deepbet(
    input_path: Path, brain_path: Path, mask_path: Path, device: str,
) -> None:
    """Run deepbet brain extraction (T1w only, very fast)."""
    with vram_guard(STEP_NAME):
        try:
            from deepbet import run_bet
        except ImportError:
            raise ImportError(
                "deepbet not installed. Install with: pip install deepbet"
            )

        run_bet(
            input=str(input_path),
            output=str(brain_path),
            mask_output=str(mask_path),
            device=device,
        )

        gc_gpu()
        logger.info(f"[{STEP_NAME}] deepbet complete → {brain_path}")
