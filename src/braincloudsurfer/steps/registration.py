"""Step 3: Registration to MNI template space.

Routes to SynthMorph (GPU, contrast-agnostic), UniGradICON (GPU), or
ANTs SyN (CPU). Produces forward and inverse warp fields plus the
registered image in template space.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..config import BCSConfig, RegistrationMethod
from ..utils.gpu import gc_gpu, vram_guard

logger = logging.getLogger(__name__)

STEP_NAME = "registration"


def run(subject: dict, config: BCSConfig) -> dict:
    """Register the brain-extracted volume to MNI space.

    Parameters
    ----------
    subject : dict
        Must contain 'brain_path' and 'subject_id'.
    config : BCSConfig

    Returns
    -------
    dict
        Updated with 'registered_path', 'fwd_warp_path', 'inv_warp_path'.
    """
    out_dir = config.subject_output_dir(subject["subject_id"])
    sid = subject["subject_id"]
    reg_path = out_dir / f"{sid}_space-{config.template}_anat.nii.gz"
    fwd_path = out_dir / f"{sid}_from-anat_to-{config.template}_xfm.nii.gz"
    inv_path = out_dir / f"{sid}_from-{config.template}_to-anat_xfm.nii.gz"

    if config.resume and reg_path.exists() and inv_path.exists():
        logger.info(f"[{STEP_NAME}] SKIP {sid}")
        subject["registered_path"] = reg_path
        subject["fwd_warp_path"] = fwd_path
        subject["inv_warp_path"] = inv_path
        return subject

    method = _resolve_method(config.registration_method)
    logger.info(f"[{STEP_NAME}] {sid}: method={method.value}")

    # Fetch MNI template
    template_path = _get_template(config.template, config.template_resolution)

    if method == RegistrationMethod.SYNTHMORPH:
        _run_synthmorph(
            subject["brain_path"], template_path,
            reg_path, fwd_path, inv_path, config.device,
        )
    elif method == RegistrationMethod.UNIGRADICON:
        _run_unigradicon(
            subject["brain_path"], template_path,
            reg_path, fwd_path, inv_path, config.device,
        )
    elif method == RegistrationMethod.ANTS:
        _run_ants(
            subject["brain_path"], template_path,
            reg_path, fwd_path, inv_path,
        )
    else:
        raise ValueError(f"Unknown registration method: {method}")

    subject["registered_path"] = reg_path
    subject["fwd_warp_path"] = fwd_path
    subject["inv_warp_path"] = inv_path
    return subject


def _resolve_method(method: RegistrationMethod) -> RegistrationMethod:
    if method != RegistrationMethod.AUTO:
        return method
    if shutil.which("mri_synthmorph"):
        return RegistrationMethod.SYNTHMORPH
    try:
        import icon_registration  # noqa: F401
        return RegistrationMethod.UNIGRADICON
    except ImportError:
        pass
    try:
        import ants  # noqa: F401
        return RegistrationMethod.ANTS
    except ImportError:
        raise RuntimeError(
            "No registration backend available. Install one of: "
            "FreeSurfer (SynthMorph), unigradicon, or antspyx."
        )


def _get_template(template: str, resolution: int) -> Path:
    """Fetch the MNI template from templateflow."""
    from templateflow import api as tflow

    path = tflow.get(
        template, resolution=resolution,
        desc=None, suffix="T1w", extension=".nii.gz",
    )
    # templateflow may return a list; take first
    if isinstance(path, list):
        path = path[0]
    return Path(path)


# ---------------------------------------------------------------------------
# SynthMorph (GPU, contrast-agnostic, ~5s)
# ---------------------------------------------------------------------------

def _run_synthmorph(
    moving: Path, fixed: Path,
    reg_path: Path, fwd_path: Path, inv_path: Path,
    device: str,
) -> None:
    """Run FreeSurfer SynthMorph joint affine + deformable registration."""
    # Forward warp (moving → fixed)
    cmd_reg = [
        "mri_synthmorph", "register",
        "-m", "joint",
        "-o", str(reg_path),
        "-t", str(fwd_path),
        str(moving), str(fixed),
    ]
    if device.startswith("cuda"):
        cmd_reg.extend(["-g", "0"])

    logger.info(f"[{STEP_NAME}] SynthMorph forward: {' '.join(cmd_reg)}")
    result = subprocess.run(cmd_reg, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"SynthMorph register failed:\n{result.stderr}")

    # Inverse warp (for atlas-to-native projection)
    cmd_inv = [
        "mri_synthmorph", "register",
        "-m", "joint",
        "-t", str(inv_path),
        str(fixed), str(moving),
    ]
    if device.startswith("cuda"):
        cmd_inv.extend(["-g", "0"])

    logger.info(f"[{STEP_NAME}] SynthMorph inverse")
    result = subprocess.run(cmd_inv, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"SynthMorph inverse failed:\n{result.stderr}")

    logger.info(f"[{STEP_NAME}] SynthMorph complete → {reg_path}")


# ---------------------------------------------------------------------------
# UniGradICON (GPU, foundation model)
# ---------------------------------------------------------------------------

def _run_unigradicon(
    moving: Path, fixed: Path,
    reg_path: Path, fwd_path: Path, inv_path: Path,
    device: str,
) -> None:
    """Run uniGradICON registration."""
    with vram_guard(STEP_NAME):
        # CLI: unigradicon-register
        cmd = [
            "unigradicon-register",
            "--moving", str(moving),
            "--fixed", str(fixed),
            "--warped", str(reg_path),
            "--transform", str(fwd_path),
            "--io_iterations", "3",
        ]
        logger.info(f"[{STEP_NAME}] UniGradICON: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            raise RuntimeError(f"UniGradICON failed:\n{result.stderr}")

        # Compute inverse
        cmd_inv = [
            "unigradicon-register",
            "--moving", str(fixed),
            "--fixed", str(moving),
            "--transform", str(inv_path),
        ]
        subprocess.run(cmd_inv, capture_output=True, text=True, timeout=300)

        gc_gpu()
        logger.info(f"[{STEP_NAME}] UniGradICON complete → {reg_path}")


# ---------------------------------------------------------------------------
# ANTs SyN (CPU, gold standard)
# ---------------------------------------------------------------------------

def _run_ants(
    moving: Path, fixed: Path,
    reg_path: Path, fwd_path: Path, inv_path: Path,
) -> None:
    """Run ANTs SyN registration via ANTsPy."""
    try:
        import ants
    except ImportError:
        raise ImportError("ANTsPy required for ANTs registration: pip install antspyx")

    fix_img = ants.image_read(str(fixed))
    mov_img = ants.image_read(str(moving))

    reg = ants.registration(
        fixed=fix_img,
        moving=mov_img,
        type_of_transform="SyN",
        syn_metric="MI",              # mutual information for cross-contrast
        syn_sampling=32,
        reg_iterations=(100, 70, 50, 20),
        verbose=False,
    )

    # Save warped image
    ants.image_write(reg["warpedmovout"], str(reg_path))

    # Save transforms (ANTs produces .nii.gz warps + .mat affines)
    # Copy the composite transform files
    import shutil
    for i, tx in enumerate(reg["fwdtransforms"]):
        dest = fwd_path.parent / f"{fwd_path.stem}_{i}{Path(tx).suffix}"
        shutil.copy2(tx, dest)
    for i, tx in enumerate(reg["invtransforms"]):
        dest = inv_path.parent / f"{inv_path.stem}_{i}{Path(tx).suffix}"
        shutil.copy2(tx, dest)

    # Also store the transform list as a JSON sidecar for reconstruction
    import json
    meta = {
        "fwdtransforms": reg["fwdtransforms"],
        "invtransforms": reg["invtransforms"],
    }
    fwd_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    logger.info(f"[{STEP_NAME}] ANTs SyN complete → {reg_path}")
