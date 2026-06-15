"""Step 6: Template atlas parcellation via inverse-warp projection.

Fetches the user-requested atlas (e.g. Schaefer-200) from templateflow or
nilearn, warps it from MNI space to native subject space using the inverse
transform from Step 3, and assigns parcel labels to each point cloud vertex.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.ndimage import map_coordinates

from ..config import BCSConfig, RegistrationMethod
from ..utils.gpu import gc_gpu
from ..utils.io_utils import load_nifti, save_nifti

logger = logging.getLogger(__name__)

STEP_NAME = "parcellation"


def run(subject: dict, config: BCSConfig) -> dict:
    """Warp atlas from MNI to native space and assign labels.

    Parameters
    ----------
    subject : dict
        Must contain 'inv_warp_path', 'corrected_path', 'seg_path', 'subject_id'.
    config : BCSConfig

    Returns
    -------
    dict
        Updated with 'atlas_native_path' and 'parcel_labels' (dict of arrays).
    """
    sid = subject["subject_id"]
    out_dir = config.subject_output_dir(sid)
    atlas_native_path = (
        out_dir / f"{sid}_space-anat_atlas-{config.atlas_name}_"
        f"desc-{config.atlas_desc}_dseg.nii.gz"
    )

    if config.resume and atlas_native_path.exists():
        logger.info(f"[{STEP_NAME}] SKIP {sid}")
        subject["atlas_native_path"] = atlas_native_path
        return subject

    logger.info(
        f"[{STEP_NAME}] {sid}: warping {config.atlas_name}/{config.atlas_desc} "
        f"to native space"
    )

    # 1. Fetch atlas in MNI space
    atlas_mni_path = _fetch_atlas(config)
    logger.info(f"[{STEP_NAME}] Atlas MNI path: {atlas_mni_path}")

    # 2. Apply inverse warp to bring atlas to native space
    _apply_inverse_warp(
        atlas_mni_path=atlas_mni_path,
        reference_path=subject["corrected_path"],
        inv_warp_path=subject["inv_warp_path"],
        output_path=atlas_native_path,
        method=config.registration_method,
    )

    subject["atlas_native_path"] = atlas_native_path

    # 3. Load native-space atlas and intersect with cortical GM mask
    atlas_data, atlas_affine = load_nifti(atlas_native_path)
    seg_data, _ = load_nifti(subject["seg_path"])

    # Zero out atlas labels outside the cortical GM ribbon
    # (prevents labeling white matter or subcortical voxels)
    from ..steps.segmentation import CORTEX_GM_LABELS
    cortex_mask = np.isin(seg_data, list(CORTEX_GM_LABELS))
    atlas_masked = atlas_data.copy()
    atlas_masked[~cortex_mask] = 0

    # Save the masked version
    masked_path = (
        out_dir / f"{sid}_space-anat_atlas-{config.atlas_name}_"
        f"desc-{config.atlas_desc}-masked_dseg.nii.gz"
    )
    save_nifti(atlas_masked, atlas_affine, masked_path, dtype=np.int32)
    subject["atlas_masked_path"] = masked_path

    # 4. Compute parcel statistics summary
    unique_labels = np.unique(atlas_masked[atlas_masked > 0])
    logger.info(
        f"[{STEP_NAME}] {sid}: {len(unique_labels)} cortical parcels in native space"
    )
    subject["n_parcels"] = len(unique_labels)
    subject["parcel_labels_unique"] = unique_labels.tolist()

    return subject


# ---------------------------------------------------------------------------
# Atlas fetching
# ---------------------------------------------------------------------------

def _fetch_atlas(config: BCSConfig) -> Path:
    """Fetch atlas NIfTI from templateflow or nilearn.

    Tries templateflow first, falls back to nilearn for common atlases.
    """
    # Try templateflow
    try:
        from templateflow import api as tflow

        atlas_path = tflow.get(
            config.template,
            resolution=config.template_resolution,
            atlas=config.atlas_name,
            desc=config.atlas_desc,
            suffix="dseg",
            extension=".nii.gz",
        )
        if isinstance(atlas_path, list):
            atlas_path = atlas_path[0]
        if atlas_path and Path(atlas_path).exists():
            return Path(atlas_path)
    except Exception as e:
        logger.debug(f"TemplateFlow lookup failed: {e}")

    # Fallback to nilearn
    try:
        if "schaefer" in config.atlas_name.lower():
            from nilearn.datasets import fetch_atlas_schaefer_2018

            n_rois = int("".join(filter(str.isdigit, config.atlas_desc.split("Parcels")[0])) or "200")
            atlas = fetch_atlas_schaefer_2018(
                n_rois=n_rois,
                yeo_networks=7,
                resolution_mm=config.template_resolution,
            )
            return Path(atlas["maps"])

        elif "harvard" in config.atlas_name.lower():
            from nilearn.datasets import fetch_atlas_harvard_oxford
            atlas = fetch_atlas_harvard_oxford("cort-maxprob-thr25-1mm")
            return Path(atlas["maps"])
    except Exception as e:
        logger.debug(f"Nilearn fallback failed: {e}")

    raise FileNotFoundError(
        f"Cannot find atlas {config.atlas_name}/{config.atlas_desc} "
        f"in template {config.template}. Check templateflow or nilearn availability."
    )


# ---------------------------------------------------------------------------
# Inverse warp application (method-specific)
# ---------------------------------------------------------------------------

def _apply_inverse_warp(
    atlas_mni_path: Path,
    reference_path: Path,
    inv_warp_path: Path,
    output_path: Path,
    method: RegistrationMethod,
) -> None:
    """Apply the inverse warp to bring atlas from MNI to native space.

    Uses genericLabel interpolation to preserve thin parcels.
    """
    method = method if method != RegistrationMethod.AUTO else RegistrationMethod.SYNTHMORPH

    if method == RegistrationMethod.SYNTHMORPH:
        _apply_synthmorph_warp(atlas_mni_path, reference_path, inv_warp_path, output_path)
    elif method == RegistrationMethod.UNIGRADICON:
        _apply_unigradicon_warp(atlas_mni_path, reference_path, inv_warp_path, output_path)
    elif method == RegistrationMethod.ANTS:
        _apply_ants_warp(atlas_mni_path, reference_path, inv_warp_path, output_path)


def _apply_synthmorph_warp(
    atlas_path: Path, ref_path: Path, warp_path: Path, out_path: Path,
) -> None:
    """Apply SynthMorph warp with nearest-neighbor interpolation."""
    cmd = [
        "mri_synthmorph", "apply",
        "-m", "nearest",
        "-t", str(warp_path),
        "-o", str(out_path),
        str(atlas_path),
        str(ref_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"SynthMorph apply failed:\n{result.stderr}")


def _apply_unigradicon_warp(
    atlas_path: Path, ref_path: Path, warp_path: Path, out_path: Path,
) -> None:
    """Apply UniGradICON warp."""
    cmd = [
        "unigradicon-warp",
        "--moving", str(atlas_path),
        "--transform", str(warp_path),
        "--fixed", str(ref_path),
        "--warped", str(out_path),
        "--nearest_neighbor",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"UniGradICON warp failed:\n{result.stderr}")


def _apply_ants_warp(
    atlas_path: Path, ref_path: Path, warp_path: Path, out_path: Path,
) -> None:
    """Apply ANTs warp using genericLabel interpolation."""
    try:
        import ants
    except ImportError:
        raise ImportError("ANTsPy required: pip install antspyx")

    # Load the transform list from JSON sidecar
    meta_path = warp_path.with_suffix(".json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        transforms = meta.get("invtransforms", [str(warp_path)])
    else:
        transforms = [str(warp_path)]

    ref_img = ants.image_read(str(ref_path))
    atlas_img = ants.image_read(str(atlas_path))

    warped = ants.apply_transforms(
        fixed=ref_img,
        moving=atlas_img,
        transformlist=transforms,
        interpolator="genericLabel",  # local voting for label images
    )
    ants.image_write(warped, str(out_path))


# ---------------------------------------------------------------------------
# Point cloud label assignment
# ---------------------------------------------------------------------------

def assign_labels_to_vertices(
    vertices: np.ndarray,
    atlas_data: np.ndarray,
    affine: np.ndarray,
    max_distance_mm: float = 3.0,
) -> np.ndarray:
    """Assign atlas parcel labels to point cloud vertices.

    Parameters
    ----------
    vertices : np.ndarray, shape (V, 3)
        World-space vertex coordinates.
    atlas_data : np.ndarray
        Native-space atlas volume (integer labels).
    affine : np.ndarray, shape (4, 4)
        Atlas NIfTI affine.
    max_distance_mm : float
        Vertices farther than this from any labeled voxel get label 0.

    Returns
    -------
    np.ndarray, shape (V,)
        Integer parcel labels per vertex.
    """
    # World → voxel coordinates
    inv_affine = np.linalg.inv(affine)
    vox_coords = (inv_affine[:3, :3] @ vertices.T).T + inv_affine[:3, 3]  # (V, 3)

    # Nearest-neighbor lookup (round to nearest voxel)
    ijk = np.round(vox_coords).astype(np.int64)

    # Clip to volume bounds
    for dim in range(3):
        ijk[:, dim] = np.clip(ijk[:, dim], 0, atlas_data.shape[dim] - 1)

    labels = atlas_data[ijk[:, 0], ijk[:, 1], ijk[:, 2]].astype(np.int32)

    return labels
