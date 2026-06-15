"""I/O utilities for neuroimaging formats and subject discovery.

Handles NIfTI, GIfTI, HDF5, and PLY serialization, plus BIDS-aware
subject discovery from input directories.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Subject discovery
# ---------------------------------------------------------------------------

def discover_subjects(input_dir: Path, participants: Optional[list[str]] = None) -> list[dict]:
    """Find subjects and their NIfTI files in a BIDS or flat directory.

    Returns a list of dicts, each containing:
      - subject_id: str (e.g. "sub-01")
      - nifti_path: Path to the anatomical NIfTI
      - contrast: str | None (detected from BIDS sidecar if available)

    Parameters
    ----------
    input_dir : Path
        Either a BIDS root (with sub-XX/anat/) or a flat dir of .nii.gz files.
    participants : list[str] | None
        If given, restrict to these subject labels.

    Returns
    -------
    list[dict]
        Subject records sorted by subject_id.
    """
    subjects = []

    # Strategy 1: BIDS layout (sub-XX/anat/*_T1w.nii.gz etc.)
    bids_dirs = sorted(input_dir.glob("sub-*/anat"))
    if bids_dirs:
        for anat_dir in bids_dirs:
            sub_id = anat_dir.parent.name
            if participants and sub_id not in participants:
                continue
            # Find all anatomical NIfTIs, preferring T1w
            niftis = sorted(anat_dir.glob("*.nii.gz")) + sorted(anat_dir.glob("*.nii"))
            if not niftis:
                logger.warning(f"No NIfTI found in {anat_dir}, skipping {sub_id}")
                continue
            # Prefer T1w, then any available
            chosen = niftis[0]
            contrast = None
            for nii in niftis:
                stem = nii.name.lower()
                if "_t1w" in stem:
                    chosen = nii
                    contrast = "t1w"
                    break
                elif "_t2w" in stem:
                    contrast = "t2w"
                elif "_flair" in stem:
                    contrast = "flair"
            subjects.append({
                "subject_id": sub_id,
                "nifti_path": chosen,
                "contrast": contrast,
            })
    else:
        # Strategy 2: flat directory of NIfTI files
        niftis = sorted(input_dir.glob("*.nii.gz")) + sorted(input_dir.glob("*.nii"))
        for i, nii in enumerate(niftis):
            sub_id = nii.stem.replace(".nii", "").split("_")[0]
            if not sub_id.startswith("sub-"):
                sub_id = f"sub-{i+1:03d}"
            if participants and sub_id not in participants:
                continue
            subjects.append({
                "subject_id": sub_id,
                "nifti_path": nii,
                "contrast": None,
            })

    logger.info(f"Discovered {len(subjects)} subject(s) in {input_dir}")
    return sorted(subjects, key=lambda s: s["subject_id"])


# ---------------------------------------------------------------------------
# NIfTI I/O
# ---------------------------------------------------------------------------

def save_nifti(data: np.ndarray, affine: np.ndarray, path: Path, dtype=None) -> Path:
    """Save a NIfTI image with proper header."""
    import nibabel as nib

    if dtype is not None:
        data = data.astype(dtype)
    img = nib.Nifti1Image(data, affine)
    img.header.set_zooms(tuple(np.abs(np.diag(affine)[:3])))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(path))
    logger.debug(f"Saved NIfTI: {path} {data.shape} {data.dtype}")
    return path


def load_nifti(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load NIfTI, return (data, affine)."""
    import nibabel as nib

    img = nib.load(str(path))
    return np.asarray(img.dataobj), img.affine.copy()


# ---------------------------------------------------------------------------
# GIfTI I/O
# ---------------------------------------------------------------------------

def save_gifti_surface(
    vertices: np.ndarray,
    faces: np.ndarray,
    path: Path,
) -> Path:
    """Save a triangle mesh as a GIfTI .surf.gii file."""
    import nibabel as nib
    from nibabel.gifti import GiftiDataArray, GiftiImage

    coord_da = GiftiDataArray(
        data=vertices.astype(np.float32),
        intent="NIFTI_INTENT_POINTSET",
        datatype="NIFTI_TYPE_FLOAT32",
    )
    face_da = GiftiDataArray(
        data=faces.astype(np.int32),
        intent="NIFTI_INTENT_TRIANGLE",
        datatype="NIFTI_TYPE_INT32",
    )
    gii = GiftiImage(darrays=[coord_da, face_da])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(gii, str(path))
    logger.debug(f"Saved GIfTI surface: {path} ({vertices.shape[0]} vertices)")
    return path


def save_gifti_metric(
    data: np.ndarray,
    path: Path,
    intent: str = "NIFTI_INTENT_SHAPE",
) -> Path:
    """Save per-vertex scalar data as a GIfTI .shape.gii or .func.gii."""
    import nibabel as nib
    from nibabel.gifti import GiftiDataArray, GiftiImage

    da = GiftiDataArray(
        data=data.astype(np.float32),
        intent=intent,
        datatype="NIFTI_TYPE_FLOAT32",
    )
    gii = GiftiImage(darrays=[da])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(gii, str(path))
    logger.debug(f"Saved GIfTI metric: {path} ({data.shape})")
    return path


# ---------------------------------------------------------------------------
# HDF5 I/O for point clouds
# ---------------------------------------------------------------------------

def save_pointcloud_h5(
    path: Path,
    coordinates: np.ndarray,
    *,
    normals: Optional[np.ndarray] = None,
    intensities: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    eigenvalues: Optional[np.ndarray] = None,
    eigenvectors: Optional[np.ndarray] = None,
    faces: Optional[np.ndarray] = None,
    metadata: Optional[dict] = None,
) -> Path:
    """Save a point cloud with optional features to HDF5."""
    import h5py

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(path), "w") as f:
        f.create_dataset("coordinates", data=coordinates.astype(np.float32),
                         compression="gzip", compression_opts=4)
        if normals is not None:
            f.create_dataset("normals", data=normals.astype(np.float32),
                             compression="gzip", compression_opts=4)
        if intensities is not None:
            f.create_dataset("intensities", data=intensities.astype(np.float32),
                             compression="gzip", compression_opts=4)
        if labels is not None:
            f.create_dataset("labels", data=labels.astype(np.int32),
                             compression="gzip", compression_opts=4)
        if eigenvalues is not None:
            f.create_dataset("eigenvalues", data=eigenvalues.astype(np.float64))
        if eigenvectors is not None:
            f.create_dataset("eigenvectors", data=eigenvectors.astype(np.float32),
                             compression="gzip", compression_opts=4)
        if faces is not None:
            f.create_dataset("faces", data=faces.astype(np.int32),
                             compression="gzip", compression_opts=4)
        if metadata:
            for k, v in metadata.items():
                f.attrs[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
    logger.debug(f"Saved point cloud H5: {path} ({coordinates.shape[0]} points)")
    return path


# ---------------------------------------------------------------------------
# BIDS derivative dataset_description.json
# ---------------------------------------------------------------------------

def write_dataset_description(output_dir: Path) -> None:
    """Write a BIDS-valid dataset_description.json."""
    desc = {
        "Name": "BrainCloudSurfer",
        "BIDSVersion": "1.9.0",
        "PipelineDescription": {
            "Name": "braincloudsurfer",
            "Version": "0.1.0",
            "Description": (
                "GPU-accelerated, contrast-agnostic neuroimaging pipeline "
                "using point clouds and spectral geometry."
            ),
        },
        "GeneratedBy": [{"Name": "braincloudsurfer", "Version": "0.1.0"}],
    }
    path = output_dir / "dataset_description.json"
    path.write_text(json.dumps(desc, indent=2))
    logger.debug(f"Wrote {path}")
