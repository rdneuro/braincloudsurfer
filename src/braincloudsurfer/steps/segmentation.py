"""Step 4: Contrast-agnostic brain segmentation.

Uses SynthSeg 2.0 to produce ~101 anatomical labels (33 subcortical + 68 DKT
cortical) from any MRI contrast. Optionally runs nuclei-level subsegmentation
(thalamic, hippocampal, amygdala) when T1w input is available.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np

from ..config import BCSConfig, SegmentationMethod
from ..utils.gpu import gc_gpu, vram_guard
from ..utils.io_utils import load_nifti, save_nifti

logger = logging.getLogger(__name__)

STEP_NAME = "segmentation"

# SynthSeg label IDs for cortical GM and WM (needed for surface extraction)
CORTEX_GM_LABELS = {3, 42}         # left/right cerebral cortex
CORTEX_WM_LABELS = {2, 41}         # left/right cerebral white matter
LEFT_HEMI_GM = 3
RIGHT_HEMI_GM = 42
LEFT_HEMI_WM = 2
RIGHT_HEMI_WM = 41

# Subcortical structure labels (aseg-level)
SUBCORTICAL_LABELS = {
    10: "Left-Thalamus", 11: "Left-Caudate", 12: "Left-Putamen",
    13: "Left-Pallidum", 17: "Left-Hippocampus", 18: "Left-Amygdala",
    26: "Left-Accumbens-area",
    49: "Right-Thalamus", 50: "Right-Caudate", 51: "Right-Putamen",
    52: "Right-Pallidum", 53: "Right-Hippocampus", 54: "Right-Amygdala",
    58: "Right-Accumbens-area",
    16: "Brain-Stem",
    7: "Left-Cerebellum-Cortex", 8: "Left-Cerebellum-WM",
    46: "Right-Cerebellum-Cortex", 47: "Right-Cerebellum-WM",
    28: "Left-VentralDC", 60: "Right-VentralDC",
}


def run(subject: dict, config: BCSConfig) -> dict:
    """Run SynthSeg segmentation on the brain-extracted volume.

    Parameters
    ----------
    subject : dict
        Must contain 'brain_path', 'corrected_path', and 'subject_id'.
    config : BCSConfig

    Returns
    -------
    dict
        Updated with 'seg_path' and optionally 'subseg_paths'.
    """
    out_dir = config.subject_output_dir(subject["subject_id"])
    sid = subject["subject_id"]
    seg_path = out_dir / f"{sid}_desc-synthseg_dseg.nii.gz"
    vol_path = out_dir / f"{sid}_desc-synthseg_volumes.csv"
    qc_path = out_dir / f"{sid}_desc-synthseg_qc.csv"

    if config.resume and seg_path.exists():
        logger.info(f"[{STEP_NAME}] SKIP {sid}")
        subject["seg_path"] = seg_path
        return subject

    logger.info(f"[{STEP_NAME}] {sid}: running SynthSeg 2.0")

    # Use the brain-extracted volume as input to SynthSeg
    input_path = subject["brain_path"]

    _run_synthseg(input_path, seg_path, vol_path, qc_path, config.device)
    subject["seg_path"] = seg_path

    # Optional: nuclei-level subsegmentation (T1 only)
    if config.subsegmentation and subject.get("contrast", "").lower() == "t1w":
        logger.info(f"[{STEP_NAME}] {sid}: running nuclei subsegmentation")
        subseg_paths = _run_subsegmentation(subject, config)
        subject["subseg_paths"] = subseg_paths
    elif config.subsegmentation:
        logger.info(
            f"[{STEP_NAME}] {sid}: skipping nuclei subsegmentation "
            f"(requires T1w, got {subject.get('contrast', 'unknown')})"
        )

    return subject


def _run_synthseg(
    input_path: Path,
    seg_path: Path,
    vol_path: Path,
    qc_path: Path,
    device: str,
) -> None:
    """Run mri_synthseg with parcellation and robust mode."""
    cmd = [
        "mri_synthseg",
        "--i", str(input_path),
        "--o", str(seg_path),
        "--vol", str(vol_path),
        "--qc", str(qc_path),
        "--parc",                # include 68 DKT cortical parcels
        "--robust",              # denoiser + QC for clinical scans
    ]
    # SynthSeg doesn't have a --gpu flag; it auto-detects GPU via TF/PyTorch
    # Set CUDA_VISIBLE_DEVICES if needed
    import os
    env = os.environ.copy()
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""

    logger.info(f"[{STEP_NAME}] Running: {' '.join(cmd)}")
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=120, env=env,
    )
    if result.returncode != 0:
        # Fallback: try Python API directly
        logger.warning(
            f"SynthSeg CLI failed ({result.returncode}), trying Python API..."
        )
        _run_synthseg_python(input_path, seg_path, device)
    else:
        logger.info(f"[{STEP_NAME}] SynthSeg complete → {seg_path}")


def _run_synthseg_python(
    input_path: Path, seg_path: Path, device: str,
) -> None:
    """Fallback: run SynthSeg via Python API if CLI unavailable."""
    with vram_guard(STEP_NAME):
        try:
            from SynthSeg.predict import predict
        except ImportError:
            raise ImportError(
                "SynthSeg not available. Install FreeSurfer or the SynthSeg package. "
                "See: https://github.com/BBillot/SynthSeg"
            )

        predict(
            path_images=str(input_path),
            path_segmentations=str(seg_path),
            robust=True,
            parc=True,
        )
        gc_gpu()
        logger.info(f"[{STEP_NAME}] SynthSeg (Python) complete → {seg_path}")


def _run_subsegmentation(subject: dict, config: BCSConfig) -> dict[str, Path]:
    """Run FreeSurfer nuclei-level subsegmentation (T1 only).

    This uses segment_subregions for thalamic, hippocampal, and amygdala nuclei.
    Requires that recon-all has been run (or at least the main segmentation).
    """
    out_dir = config.subject_output_dir(subject["subject_id"])
    subseg_paths = {}

    # Thalamic nuclei
    for structure in ["thalamus", "hippo-amygdala", "brainstem"]:
        out = out_dir / f"{subject['subject_id']}_desc-{structure}_dseg.nii.gz"
        if config.resume and out.exists():
            subseg_paths[structure] = out
            continue

        cmd = [
            "segment_subregions", structure,
            "--cross", subject["subject_id"],
            "--out", str(out),
            "--sd", str(out_dir.parent),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode == 0:
                subseg_paths[structure] = out
                logger.info(f"[{STEP_NAME}] {structure} subseg → {out}")
            else:
                logger.warning(f"[{STEP_NAME}] {structure} subseg failed: {result.stderr[:200]}")
        except FileNotFoundError:
            logger.warning(f"[{STEP_NAME}] segment_subregions not found, skipping {structure}")
            break

    return subseg_paths


# ---------------------------------------------------------------------------
# Helper: extract tissue masks from SynthSeg output
# ---------------------------------------------------------------------------

def extract_tissue_masks(seg_data: np.ndarray) -> dict[str, np.ndarray]:
    """Extract binary masks for cortical GM, WM, and subcortical structures.

    Parameters
    ----------
    seg_data : np.ndarray
        SynthSeg segmentation volume (integer labels).

    Returns
    -------
    dict[str, np.ndarray]
        Mapping of tissue name → binary mask.
    """
    masks = {}

    # Cortical ribbon per hemisphere
    masks["cortex_lh"] = seg_data == LEFT_HEMI_GM
    masks["cortex_rh"] = seg_data == RIGHT_HEMI_GM
    masks["cortex"] = masks["cortex_lh"] | masks["cortex_rh"]

    # White matter per hemisphere
    masks["wm_lh"] = seg_data == LEFT_HEMI_WM
    masks["wm_rh"] = seg_data == RIGHT_HEMI_WM
    masks["wm"] = masks["wm_lh"] | masks["wm_rh"]

    # Cortical ribbon (GM + WM combined, for thickness estimation)
    masks["ribbon_lh"] = masks["cortex_lh"] | masks["wm_lh"]
    masks["ribbon_rh"] = masks["cortex_rh"] | masks["wm_rh"]

    # Individual subcortical structures
    for label_id, name in SUBCORTICAL_LABELS.items():
        masks[name] = seg_data == label_id

    # All subcortical
    subcort_mask = np.zeros_like(seg_data, dtype=bool)
    for label_id in SUBCORTICAL_LABELS:
        subcort_mask |= (seg_data == label_id)
    masks["subcortical"] = subcort_mask

    return masks
