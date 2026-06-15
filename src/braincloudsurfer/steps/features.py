"""Step 7: Feature extraction from point clouds and meshes.

Computes per-parcel morphometric and spectral features:
  - From volume PCs: volume, intensity stats, voxel count
  - From surface PCs/meshes: surface area, curvature, LBO eigenpairs,
    ShapeDNA, HKS, WKS, GPS

The LBO computation routes through lapy (mesh FEM) or robust_laplacian
(mesh-free point cloud), depending on config and data availability.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.sparse.linalg import eigsh

from ..config import BCSConfig, LBOBackend
from ..utils.gpu import gc_gpu

logger = logging.getLogger(__name__)

STEP_NAME = "feature_extraction"


def run(subject: dict, config: BCSConfig) -> dict:
    """Extract morphometric and spectral features for all structures.

    Parameters
    ----------
    subject : dict
        Must contain 'seg_path', 'atlas_native_path', 'corrected_path',
        and surface/pointcloud paths from previous steps.
    config : BCSConfig

    Returns
    -------
    dict
        Updated with 'features' dict and 'stats_path' (TSV file).
    """
    sid = subject["subject_id"]
    stats_dir = config.subject_stats_dir(sid)
    stats_path = stats_dir / f"{sid}_desc-morphometrics_stats.tsv"

    if config.resume and stats_path.exists():
        logger.info(f"[{STEP_NAME}] SKIP {sid}")
        subject["stats_path"] = stats_path
        return subject

    from ..utils.io_utils import load_nifti
    from ..steps.segmentation import SUBCORTICAL_LABELS, extract_tissue_masks
    from ..steps.parcellation import assign_labels_to_vertices

    # Load data
    seg_data, seg_affine = load_nifti(subject["seg_path"])
    mri_data, _ = load_nifti(subject["corrected_path"])
    voxel_dims = tuple(np.abs(np.diag(seg_affine)[:3]))
    voxel_vol = float(np.prod(voxel_dims))

    # Load atlas if available
    atlas_data = None
    if "atlas_native_path" in subject:
        atlas_data, atlas_affine = load_nifti(subject["atlas_native_path"])

    all_features = []

    # --- Cortical parcels ---
    if atlas_data is not None:
        logger.info(f"[{STEP_NAME}] {sid}: computing cortical parcel features")
        unique_parcels = np.unique(atlas_data[atlas_data > 0])

        for parcel_id in unique_parcels:
            parcel_mask = atlas_data == parcel_id
            # Intersect with cortical GM
            from ..steps.segmentation import CORTEX_GM_LABELS
            gm_mask = np.isin(seg_data, list(CORTEX_GM_LABELS))
            parcel_mask = parcel_mask & gm_mask

            n_vox = parcel_mask.sum()
            if n_vox < 5:
                continue

            feat = {
                "subject_id": sid,
                "structure": f"parcel_{parcel_id:04d}",
                "label_id": int(parcel_id),
                "type": "cortical",
                "volume_mm3": float(n_vox * voxel_vol),
                "n_voxels": int(n_vox),
                "mean_intensity": float(mri_data[parcel_mask].mean()),
                "std_intensity": float(mri_data[parcel_mask].std()),
            }

            # Surface features for parcels with enough voxels
            if n_vox > 50:
                surf_feats = _compute_surface_features(
                    parcel_mask, voxel_dims, seg_affine, config,
                )
                feat.update(surf_feats)

            all_features.append(feat)

    # --- Whole cortex per hemisphere ---
    masks = extract_tissue_masks(seg_data)
    for hemi in ["lh", "rh"]:
        cortex_mask = masks[f"cortex_{hemi}"]
        n_vox = cortex_mask.sum()
        if n_vox < 100:
            continue

        feat = {
            "subject_id": sid,
            "structure": f"cortex_{hemi}",
            "label_id": -1,
            "type": "cortical_whole",
            "volume_mm3": float(n_vox * voxel_vol),
            "n_voxels": int(n_vox),
            "mean_intensity": float(mri_data[cortex_mask].mean()),
            "std_intensity": float(mri_data[cortex_mask].std()),
        }

        # Use pre-extracted surface if available
        surface_key = f"pial_{hemi}"
        if surface_key in subject.get("surfaces", {}):
            import h5py
            pc_key = f"pial_{hemi}"
            if pc_key in subject.get("pointclouds", {}):
                pc_path = subject["pointclouds"][pc_key]
                with h5py.File(str(pc_path), "r") as f:
                    verts = f["coordinates"][:]
                    faces = f["faces"][:] if "faces" in f else None

                if faces is not None:
                    spectral = _compute_spectral_features(
                        verts, faces, config.n_eigenvalues,
                        config.hks_n_timescales, config.wks_n_scales,
                        config.lbo_backend,
                    )
                    feat.update(spectral)

        all_features.append(feat)

    # --- Subcortical structures ---
    logger.info(f"[{STEP_NAME}] {sid}: computing subcortical features")
    for label_id, name in SUBCORTICAL_LABELS.items():
        mask = seg_data == label_id
        n_vox = mask.sum()
        if n_vox < 10:
            continue

        feat = {
            "subject_id": sid,
            "structure": name,
            "label_id": int(label_id),
            "type": "subcortical",
            "volume_mm3": float(n_vox * voxel_vol),
            "n_voxels": int(n_vox),
            "mean_intensity": float(mri_data[mask].mean()),
            "std_intensity": float(mri_data[mask].std()),
        }

        # Surface features
        if n_vox > 50:
            surf_feats = _compute_surface_features(
                mask, voxel_dims, seg_affine, config,
            )
            feat.update(surf_feats)

        all_features.append(feat)

    # --- Save TSV ---
    _save_features_tsv(all_features, stats_path)
    subject["stats_path"] = stats_path
    subject["features"] = all_features

    logger.info(
        f"[{STEP_NAME}] {sid}: {len(all_features)} structures processed → {stats_path}"
    )
    return subject


# ---------------------------------------------------------------------------
# Surface feature computation from binary mask
# ---------------------------------------------------------------------------

def _compute_surface_features(
    mask: np.ndarray,
    voxel_dims: tuple[float, ...],
    affine: np.ndarray,
    config: BCSConfig,
) -> dict:
    """Extract surface via marching cubes and compute spectral features."""
    from ..steps.pointcloud import _extract_surface

    verts, faces = _extract_surface(mask, voxel_dims, affine)
    if verts is None or faces is None or verts.shape[0] < 20:
        return {"surface_area_mm2": 0.0}

    feats = {}

    # Surface area via trimesh
    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        feats["surface_area_mm2"] = float(mesh.area)
        feats["mean_curvature_mean"] = float(mesh.vertex_normals.mean())
    except (ImportError, Exception):
        feats["surface_area_mm2"] = _triangle_areas(verts, faces).sum()

    # Spectral features (only if enough vertices for stable eigenpairs)
    n_eig = min(config.n_eigenvalues, verts.shape[0] // 3)
    if n_eig >= 5:
        spectral = _compute_spectral_features(
            verts, faces, n_eig,
            config.hks_n_timescales, config.wks_n_scales,
            config.lbo_backend,
        )
        feats.update(spectral)

    return feats


# ---------------------------------------------------------------------------
# LBO eigenpairs
# ---------------------------------------------------------------------------

def compute_lbo_eigenpairs(
    vertices: np.ndarray,
    faces: np.ndarray,
    n_eigenvalues: int = 50,
    backend: LBOBackend = LBOBackend.AUTO,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute LBO eigenpairs on a triangle mesh.

    Parameters
    ----------
    vertices : np.ndarray, shape (V, 3)
    faces : np.ndarray, shape (F, 3)
    n_eigenvalues : int
    backend : LBOBackend

    Returns
    -------
    eigenvalues : np.ndarray, shape (K,)
    eigenvectors : np.ndarray, shape (V, K)
    """
    if backend == LBOBackend.AUTO:
        try:
            import lapy  # noqa: F401
            backend = LBOBackend.LAPY
        except ImportError:
            backend = LBOBackend.ROBUST_LAPLACIAN

    if backend == LBOBackend.LAPY:
        return _lbo_lapy(vertices, faces, n_eigenvalues)
    else:
        return _lbo_robust_laplacian(vertices, faces, n_eigenvalues)


def _lbo_lapy(
    vertices: np.ndarray, faces: np.ndarray, k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """LBO via lapy FEM (gold standard for meshes)."""
    import lapy

    mesh = lapy.TriaMesh(v=vertices.astype(np.float64), t=faces.astype(np.int32))
    solver = lapy.Solver(mesh)
    evals, evecs = solver.eigs(k=k)
    return evals.astype(np.float64), evecs.astype(np.float64)


def _lbo_robust_laplacian(
    vertices: np.ndarray, faces: np.ndarray, k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """LBO via robust-laplacians (Sharp & Crane, SGP 2020)."""
    import robust_laplacian
    import scipy.sparse as sp

    L, M = robust_laplacian.mesh_laplacian(vertices.astype(np.float64), faces.astype(np.int32))

    # Generalized eigenvalue problem: L @ x = λ M @ x
    # Use shift-invert for smallest eigenvalues
    evals, evecs = eigsh(L, k=k, M=M, sigma=-0.01, which="LM")

    # Sort by ascending eigenvalue
    order = np.argsort(evals)
    return evals[order].astype(np.float64), evecs[:, order].astype(np.float64)


# ---------------------------------------------------------------------------
# Spectral descriptors
# ---------------------------------------------------------------------------

def _compute_spectral_features(
    vertices: np.ndarray,
    faces: np.ndarray,
    n_eigenvalues: int,
    n_hks_times: int,
    n_wks_scales: int,
    backend: LBOBackend,
) -> dict:
    """Compute all spectral descriptors from a mesh.

    Returns a flat dict of scalar summary statistics suitable for TSV output.
    """
    feats = {}

    try:
        evals, evecs = compute_lbo_eigenpairs(vertices, faces, n_eigenvalues, backend)
    except Exception as e:
        logger.warning(f"LBO eigenpair computation failed: {e}")
        return feats

    # Exclude λ₀ ≈ 0 (constant eigenfunction)
    evals_pos = evals[1:]
    evecs_pos = evecs[:, 1:]

    if len(evals_pos) < 3:
        return feats

    # --- ShapeDNA: normalized eigenvalue spectrum ---
    surface_area = _triangle_areas(vertices, faces).sum()
    shapedna = evals_pos / (surface_area if surface_area > 0 else 1.0)
    feats["shapedna_mean"] = float(shapedna.mean())
    feats["shapedna_std"] = float(shapedna.std())
    # Store first 10 eigenvalues as individual columns
    for i in range(min(10, len(shapedna))):
        feats[f"shapedna_{i+1}"] = float(shapedna[i])

    # --- HKS: Heat Kernel Signature ---
    t_min = 4.0 * np.log(10) / evals_pos[-1]
    t_max = 4.0 * np.log(10) / max(evals_pos[0], 1e-10)
    t_values = np.logspace(np.log10(t_min), np.log10(t_max), n_hks_times)

    # HKS(x, t) = Σᵢ exp(-λᵢ·t) · φᵢ(x)²
    phi_sq = evecs_pos ** 2  # (V, K-1)
    decay = np.exp(-evals_pos[np.newaxis, :] * t_values[:, np.newaxis])  # (T, K-1)
    hks = phi_sq @ decay.T  # (V, T)

    feats["hks_mean"] = float(hks.mean())
    feats["hks_std"] = float(hks.std())
    # Mean HKS across vertices per timescale
    hks_profile = hks.mean(axis=0)  # (T,)
    for i in range(min(5, len(hks_profile))):
        feats[f"hks_t{i}"] = float(hks_profile[i])

    # --- WKS: Wave Kernel Signature ---
    log_evals = np.log(np.maximum(evals_pos, 1e-10))
    e_min, e_max = log_evals[0], log_evals[-1]
    energies = np.linspace(e_min, e_max, n_wks_scales)
    sigma = (e_max - e_min) / n_wks_scales * 2.0

    # WKS(x, e) = Σᵢ exp(-(e - log λᵢ)² / 2σ²) · φᵢ(x)²
    diff = energies[:, np.newaxis] - log_evals[np.newaxis, :]  # (E, K-1)
    weights = np.exp(-diff**2 / (2.0 * sigma**2))  # (E, K-1)
    wks = phi_sq @ weights.T  # (V, E)

    feats["wks_mean"] = float(wks.mean())
    feats["wks_std"] = float(wks.std())

    # --- Weyl law R² (how well eigenvalues follow 4πn/A) ---
    n_idx = np.arange(1, len(evals_pos) + 1)
    weyl_predicted = 4.0 * np.pi * n_idx / max(surface_area, 1e-6)
    ss_res = np.sum((evals_pos - weyl_predicted) ** 2)
    ss_tot = np.sum((evals_pos - evals_pos.mean()) ** 2)
    feats["weyl_r2"] = float(1.0 - ss_res / max(ss_tot, 1e-10))

    gc_gpu()
    return feats


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area of each triangle in a mesh."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    return 0.5 * np.linalg.norm(cross, axis=1)


def _save_features_tsv(features: list[dict], path: Path) -> None:
    """Save features list to a TSV file."""
    if not features:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    # Collect all column names across all feature dicts
    all_keys = []
    seen = set()
    for f in features:
        for k in f:
            if k not in seen:
                all_keys.append(k)
                seen.add(k)

    with open(path, "w") as fh:
        fh.write("\t".join(all_keys) + "\n")
        for feat in features:
            row = []
            for k in all_keys:
                val = feat.get(k, "n/a")
                if isinstance(val, float):
                    row.append(f"{val:.6g}")
                else:
                    row.append(str(val))
            fh.write("\t".join(row) + "\n")
