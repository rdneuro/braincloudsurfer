"""Step 1: Bias field correction.

Routes to DeepN4 (GPU, T1 only) or N4ITK via ANTsPy (CPU, any contrast)
based on the detected MRI contrast. Outputs the corrected volume and the
estimated bias field.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..config import BCSConfig, BiasMethod, MRIContrast
from ..utils.gpu import gc_gpu, vram_guard
from ..utils.io_utils import load_nifti, save_nifti

logger = logging.getLogger(__name__)

STEP_NAME = "bias_correction"


def run(subject: dict, config: BCSConfig) -> dict:
    """Apply N4 bias field correction to the input volume.

    Parameters
    ----------
    subject : dict
        Must contain 'nifti_path' (Path) and 'subject_id' (str).
        May contain 'contrast' (str | None).
    config : BCSConfig
        Pipeline configuration.

    Returns
    -------
    dict
        Updated subject dict with 'corrected_path' added.
    """
    out_dir = config.subject_output_dir(subject["subject_id"])
    out_path = out_dir / f"{subject['subject_id']}_desc-preproc_anat.nii.gz"

    # Checkpoint: skip if output exists
    if config.resume and out_path.exists():
        logger.info(f"[{STEP_NAME}] SKIP {subject['subject_id']}: {out_path} exists")
        subject["corrected_path"] = out_path
        return subject

    method = _resolve_method(config.bias_method, subject.get("contrast"))
    logger.info(
        f"[{STEP_NAME}] {subject['subject_id']}: method={method.value}, "
        f"input={subject['nifti_path']}"
    )

    if method == BiasMethod.SKIP:
        # Just symlink or copy
        import shutil
        shutil.copy2(subject["nifti_path"], out_path)
        subject["corrected_path"] = out_path
        return subject

    if method == BiasMethod.DEEPN4:
        _run_deepn4(subject["nifti_path"], out_path, config.device)
    else:
        _run_n4itk(subject["nifti_path"], out_path)

    subject["corrected_path"] = out_path
    return subject


# ---------------------------------------------------------------------------
# Method resolution
# ---------------------------------------------------------------------------

def _resolve_method(bias_method: BiasMethod, contrast: str | None) -> BiasMethod:
    """Pick concrete method when AUTO is specified."""
    if bias_method != BiasMethod.AUTO:
        return bias_method
    # DeepN4 is only validated on T1w — use N4ITK for everything else
    if contrast and contrast.lower() == "t1w":
        return BiasMethod.DEEPN4
    return BiasMethod.N4ITK


# ---------------------------------------------------------------------------
# DeepN4 (GPU, T1 only)
# ---------------------------------------------------------------------------

def _run_deepn4(input_path: Path, output_path: Path, device: str) -> None:
    """Run DIPY DeepN4 bias correction on GPU."""
    with vram_guard(STEP_NAME):
        import nibabel as nib
        from dipy.nn.torch.deepn4 import DeepN4

        img = nib.load(str(input_path))
        data = np.asarray(img.dataobj, dtype=np.float32)
        affine = img.affine
        voxsize = tuple(img.header.get_zooms()[:3])

        model = DeepN4()
        model.fetch_default_weights()
        corrected = model.predict(data, affine, voxsize=voxsize)

        # Explicit model cleanup before saving (frees GPU memory)
        del model
        gc_gpu()

        save_nifti(corrected, affine, output_path)
        logger.info(f"[{STEP_NAME}] DeepN4 complete → {output_path}")


# ---------------------------------------------------------------------------
# N4ITK via ANTsPy (CPU, any contrast)
# ---------------------------------------------------------------------------

def _run_n4itk(input_path: Path, output_path: Path) -> None:
    """Run N4 bias field correction via ANTsPy (CPU, contrast-agnostic)."""
    try:
        import ants
    except ImportError:
        raise ImportError(
            "ANTsPy is required for N4ITK bias correction on non-T1 contrasts. "
            "Install with: pip install antspyx"
        )

    img = ants.image_read(str(input_path))

    # N4 with sensible defaults for clinical scans
    corrected = ants.n4_bias_field_correction(
        img,
        shrink_factor=4,            # speed vs accuracy tradeoff
        convergence={"iters": [50, 50, 50, 50], "tol": 1e-6},
        spline_param=200,           # B-spline fitting resolution (mm)
        verbose=False,
    )

    ants.image_write(corrected, str(output_path))
    logger.info(f"[{STEP_NAME}] N4ITK (ANTsPy) complete → {output_path}")
