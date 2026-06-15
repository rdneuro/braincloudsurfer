"""Step 5: Point cloud generation from segmentation volumes.

Produces two types of point clouds for each structure:
  - VOLUME point clouds: all voxels (for volume, intensity, thickness)
  - SURFACE point clouds: marching cubes mesh (for area, LBO, curvature)

Also estimates cortical thickness via bidirectional nearest-neighbor distances
between the WM and pial (outer cortex) surfaces.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from ..config import BCSConfig
from ..steps.segmentation import SUBCORTICAL_LABELS, extract_tissue_masks
from ..utils.gpu import gc_gpu
from ..utils.io_utils import (
    load_nifti,
    save_gifti_surface,
    save_nifti,
    save_pointcloud_h5,
)

logger = logging.getLogger(__name__)

STEP_NAME = "pointcloud_generation"


def run(subject: dict, config: BCSConfig) -> dict:
    """Generate volume and surface point clouds from segmentation.

    Parameters
    ----------
    subject : dict
        Must contain 'seg_path', 'corrected_path', 'subject_id'.
    config : BCSConfig

    Returns
    -------
    dict
        Updated with paths to surface meshes, point clouds, and thickness maps.
    """
    sid = subject["subject_id"]
    out_anat = config.subject_output_dir(sid)
    out_pc = config.subject_pc_dir(sid)

    # Load segmentation and original MRI
    seg_data, seg_affine = load_nifti(subject["seg_path"])
    mri_data, _ = load_nifti(subject["corrected_path"])
    voxel_dims = tuple(np.abs(np.diag(seg_affine)[:3]))

    logger.info(f"[{STEP_NAME}] {sid}: extracting tissue masks")
    masks = extract_tissue_masks(seg_data)

    subject["surfaces"] = {}
    subject["pointclouds"] = {}

    # --- Cortical surfaces per hemisphere ---
    for hemi, hemi_label in [("lh", "cortex_lh"), ("rh", "cortex_rh")]:
        hemi_tag = "L" if hemi == "lh" else "R"
        wm_label = f"wm_{hemi}"

        # Pial surface (outer boundary of cortical GM)
        pial_verts, pial_faces = _extract_surface(
            masks[hemi_label], voxel_dims, seg_affine,
        )
        # WM surface (outer boundary of white matter)
        wm_verts, wm_faces = _extract_surface(
            masks[wm_label], voxel_dims, seg_affine,
        )

        if pial_verts is None or wm_verts is None:
            logger.warning(f"[{STEP_NAME}] {sid}: empty {hemi} surfaces, skipping")
            continue

        # Save surfaces as GIfTI
        if config.save_gifti:
            pial_path = out_anat / f"{sid}_hemi-{hemi_tag}_pial.surf.gii"
            wm_path = out_anat / f"{sid}_hemi-{hemi_tag}_wm.surf.gii"
            save_gifti_surface(pial_verts, pial_faces, pial_path)
            save_gifti_surface(wm_verts, wm_faces, wm_path)
            subject["surfaces"][f"pial_{hemi}"] = pial_path
            subject["surfaces"][f"wm_{hemi}"] = wm_path

        # Estimate cortical thickness (bidirectional NN distance)
        thickness = _estimate_thickness(wm_verts, pial_verts)
        if config.save_gifti:
            from ..utils.io_utils import save_gifti_metric
            thick_path = out_anat / f"{sid}_hemi-{hemi_tag}_desc-thickness_shape.gii"
            save_gifti_metric(thickness, thick_path)
            subject["surfaces"][f"thickness_{hemi}"] = thick_path

        # Save surface point cloud with mesh connectivity
        if config.save_pointclouds:
            pc_path = out_pc / f"{sid}_hemi-{hemi_tag}_desc-pial-surf_pointcloud.h5"
            # Compute normals via trimesh
            normals = _compute_normals(pial_verts, pial_faces)
            # Sample intensities at vertex locations
            intensities = _sample_intensities(pial_verts, mri_data, seg_affine)
            save_pointcloud_h5(
                pc_path, pial_verts,
                normals=normals,
                intensities=intensities,
                faces=pial_faces,
                metadata={
                    "hemisphere": hemi,
                    "surface_type": "pial",
                    "n_vertices": int(pial_verts.shape[0]),
                    "n_faces": int(pial_faces.shape[0]),
                },
            )
            subject["pointclouds"][f"pial_{hemi}"] = pc_path

        logger.info(
            f"[{STEP_NAME}] {sid} {hemi}: pial={pial_verts.shape[0]}v, "
            f"wm={wm_verts.shape[0]}v, thickness mean={thickness.mean():.2f}mm"
        )

    # --- Volume point clouds for subcortical structures ---
    if config.save_pointclouds:
        for label_id, name in SUBCORTICAL_LABELS.items():
            mask = seg_data == label_id
            n_vox = mask.sum()
            if n_vox < 10:
                continue

            coords = _mask_to_world_coords(mask, seg_affine)
            intensities = mri_data[mask].astype(np.float32)
            volume_mm3 = n_vox * np.prod(voxel_dims)

            safe_name = name.lower().replace("-", "_")
            pc_path = out_pc / f"{sid}_desc-{safe_name}-vol_pointcloud.h5"
            save_pointcloud_h5(
                pc_path, coords,
                intensities=intensities,
                metadata={
                    "structure": name,
                    "label_id": label_id,
                    "volume_mm3": float(volume_mm3),
                    "n_voxels": int(n_vox),
                    "mean_intensity": float(intensities.mean()),
                },
            )
            subject["pointclouds"][safe_name] = pc_path

        # Also extract subcortical surfaces for LBO analysis
        for label_id, name in SUBCORTICAL_LABELS.items():
            mask = seg_data == label_id
            if mask.sum() < 50:
                continue
            verts, faces = _extract_surface(mask, voxel_dims, seg_affine)
            if verts is not None and verts.shape[0] > 20:
                safe_name = name.lower().replace("-", "_")
                pc_path = out_pc / f"{sid}_desc-{safe_name}-surf_pointcloud.h5"
                normals = _compute_normals(verts, faces)
                save_pointcloud_h5(
                    pc_path, verts,
                    normals=normals,
                    faces=faces,
                    metadata={
                        "structure": name,
                        "label_id": label_id,
                        "surface_type": "surface",
                        "n_vertices": int(verts.shape[0]),
                    },
                )

    logger.info(f"[{STEP_NAME}] {sid}: point cloud generation complete")
    return subject


# ---------------------------------------------------------------------------
# Surface extraction via marching cubes
# ---------------------------------------------------------------------------

def _extract_surface(
    binary_mask: np.ndarray,
    voxel_dims: tuple[float, ...],
    affine: np.ndarray,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract a triangle mesh from a binary mask via marching cubes.

    Parameters
    ----------
    binary_mask : np.ndarray, shape (X, Y, Z)
        Binary tissue mask.
    voxel_dims : tuple
        Voxel size in mm (dx, dy, dz).
    affine : np.ndarray, shape (4, 4)
        NIfTI affine matrix (voxel → world RAS).

    Returns
    -------
    vertices : np.ndarray, shape (V, 3) or None
        World-space vertex coordinates in mm.
    faces : np.ndarray, shape (F, 3) or None
        Triangle face indices.
    """
    from skimage.measure import marching_cubes

    if binary_mask.sum() < 10:
        return None, None

    try:
        # Smooth the mask slightly to reduce staircase artifacts
        from scipy.ndimage import gaussian_filter
        smoothed = gaussian_filter(binary_mask.astype(np.float32), sigma=0.5)

        verts_vox, faces, normals, _ = marching_cubes(
            smoothed, level=0.5, spacing=voxel_dims,
        )
    except (ValueError, RuntimeError) as e:
        logger.warning(f"Marching cubes failed: {e}")
        return None, None

    # Transform vertices from voxel space to world (RAS) coordinates
    # marching_cubes with spacing already gives mm coordinates relative to
    # the volume origin, but we need to apply the affine translation
    ones = np.ones((verts_vox.shape[0], 1), dtype=np.float32)
    # Convert back to voxel indices, then apply full affine
    verts_ijk = verts_vox / np.array(voxel_dims)  # (V, 3)
    verts_world = (affine[:3, :3] @ verts_ijk.T).T + affine[:3, 3]  # (V, 3)

    # Clean mesh with trimesh
    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=verts_world, faces=faces, process=True)
        mesh.fix_normals()
        mesh.remove_degenerate_faces()
        mesh.remove_duplicate_faces()
        return mesh.vertices.astype(np.float32), mesh.faces.astype(np.int32)
    except ImportError:
        return verts_world.astype(np.float32), faces.astype(np.int32)


# ---------------------------------------------------------------------------
# Thickness estimation
# ---------------------------------------------------------------------------

def _estimate_thickness(
    wm_vertices: np.ndarray,
    pial_vertices: np.ndarray,
) -> np.ndarray:
    """Estimate cortical thickness via bidirectional nearest-neighbor distance.

    For each WM vertex, find the closest pial vertex, and vice versa.
    Thickness at each pial vertex ≈ average of the two directions.

    Parameters
    ----------
    wm_vertices : np.ndarray, shape (Vw, 3)
    pial_vertices : np.ndarray, shape (Vp, 3)

    Returns
    -------
    np.ndarray, shape (Vp,)
        Estimated thickness at each pial vertex (in mm).
    """
    tree_pial = cKDTree(pial_vertices)
    tree_wm = cKDTree(wm_vertices)

    # WM → pial distances
    d_wm_to_pial, idx_wm_to_pial = tree_pial.query(wm_vertices, k=1)

    # Pial → WM distances
    d_pial_to_wm, idx_pial_to_wm = tree_wm.query(pial_vertices, k=1)

    # At each pial vertex: average its own distance to WM with
    # the distance from its nearest WM vertex back to pial
    thickness = np.zeros(pial_vertices.shape[0], dtype=np.float32)
    thickness[:] = d_pial_to_wm  # one direction

    # Add reverse direction contribution where available
    # For pial vertices that are "nearest" to some WM vertex
    np.add.at(thickness, idx_wm_to_pial, d_wm_to_pial)
    counts = np.ones(pial_vertices.shape[0], dtype=np.float32)
    np.add.at(counts, idx_wm_to_pial, 1.0)
    thickness /= counts

    # Clip to physiological range (0.5–6 mm typical cortical thickness)
    thickness = np.clip(thickness, 0.1, 8.0)

    return thickness


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mask_to_world_coords(mask: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Convert a binary mask to world-space coordinates."""
    import nibabel as nib
    ijk = np.argwhere(mask)  # (N, 3)
    return nib.affines.apply_affine(affine, ijk).astype(np.float32)


def _compute_normals(
    vertices: np.ndarray, faces: np.ndarray,
) -> Optional[np.ndarray]:
    """Compute per-vertex normals via trimesh."""
    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        return mesh.vertex_normals.astype(np.float32)
    except (ImportError, Exception):
        return None


def _sample_intensities(
    vertices: np.ndarray,
    mri_data: np.ndarray,
    affine: np.ndarray,
) -> np.ndarray:
    """Sample MRI intensities at vertex locations via trilinear interpolation."""
    from scipy.ndimage import map_coordinates

    # World → voxel coordinates
    inv_affine = np.linalg.inv(affine)
    vox_coords = (inv_affine[:3, :3] @ vertices.T).T + inv_affine[:3, 3]  # (V, 3)

    # Trilinear interpolation
    intensities = map_coordinates(
        mri_data.astype(np.float32),
        vox_coords.T,
        order=1,
        mode="nearest",
    )
    return intensities.astype(np.float32)
