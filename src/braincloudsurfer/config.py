"""Pipeline configuration with validation and hardware-aware defaults.

All pipeline parameters live here as a single Pydantic model so they can be
(de)serialized to JSON, validated at startup, and passed immutably through
every pipeline step.
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enums for constrained choices
# ---------------------------------------------------------------------------
class MRIContrast(str, Enum):
    """Supported MRI contrasts (auto = detect from BIDS metadata)."""
    AUTO = "auto"
    T1W = "t1w"
    T2W = "t2w"
    FLAIR = "flair"
    STIR = "stir"
    PD = "pd"
    OTHER = "other"


class BiasMethod(str, Enum):
    DEEPN4 = "deepn4"          # GPU, T1-only
    N4ITK = "n4itk"            # CPU, contrast-agnostic (via ANTsPy)
    AUTO = "auto"              # DeepN4 if T1, else N4ITK
    SKIP = "skip"


class ExtractionMethod(str, Enum):
    SYNTHSTRIP = "synthstrip"  # contrast-agnostic, gold standard
    HDBET = "hdbet"            # robust to pathology
    DEEPBET = "deepbet"        # fastest, T1-only
    AUTO = "auto"              # SynthStrip, fallback to HD-BET


class RegistrationMethod(str, Enum):
    SYNTHMORPH = "synthmorph"  # fastest, contrast-agnostic
    UNIGRADICON = "unigradicon"
    ANTS = "ants"              # CPU gold standard
    AUTO = "auto"              # SynthMorph first


class SegmentationMethod(str, Enum):
    SYNTHSEG = "synthseg"
    AUTO = "auto"


class LBOBackend(str, Enum):
    LAPY = "lapy"                     # mesh-based FEM (gold standard)
    ROBUST_LAPLACIAN = "robust_laplacian"  # mesh-free point cloud
    AUTO = "auto"                     # lapy if mesh available


# ---------------------------------------------------------------------------
# Main config
# ---------------------------------------------------------------------------
class BCSConfig(BaseModel):
    """BrainCloudSurfer pipeline configuration.

    Parameters
    ----------
    input_dir : Path
        BIDS-formatted input directory, or a directory containing NIfTI files.
    output_dir : Path
        BIDS-derivatives output directory.
    participants : list[str] | None
        Specific participant labels (e.g. ["sub-01", "sub-02"]).
        If None, all subjects found in input_dir are processed.
    contrast : MRIContrast
        MRI contrast type. 'auto' attempts detection from BIDS sidecar.

    Processing options
    ------------------
    bias_method : BiasMethod
    extraction_method : ExtractionMethod
    registration_method : RegistrationMethod
    segmentation_method : SegmentationMethod
    lbo_backend : LBOBackend

    Atlas / parcellation
    --------------------
    atlas_name : str
        Atlas identifier for templateflow (e.g. "Schaefer2018").
    atlas_desc : str
        Atlas description/variant (e.g. "200Parcels7Networks").
    template : str
        Reference template space (e.g. "MNI152NLin2009cAsym").

    Feature extraction
    ------------------
    n_eigenvalues : int
        Number of LBO eigenvalues to compute per surface.
    hks_n_timescales : int
    wks_n_scales : int
    subsegmentation : bool
        Enable nuclei-level subcortical subsegmentation (requires T1).

    Output control
    --------------
    save_nifti : bool
    save_gifti : bool
    save_pointclouds : bool

    Resource limits
    ---------------
    max_vram_gb : float | None
        Maximum GPU VRAM to use (None = auto-detect).
    max_ram_gb : float | None
        Maximum system RAM to use (None = 80% of available).
    n_parallel : int
        Number of subjects to process in parallel (CPU steps only).
    device : str
        PyTorch device string ('cuda', 'cuda:0', 'cpu').
    """

    # --- Paths ---
    input_dir: Path
    output_dir: Path = Path("derivatives/braincloudsurfer")
    participants: Optional[list[str]] = None
    contrast: MRIContrast = MRIContrast.AUTO

    # --- Processing methods ---
    bias_method: BiasMethod = BiasMethod.AUTO
    extraction_method: ExtractionMethod = ExtractionMethod.AUTO
    registration_method: RegistrationMethod = RegistrationMethod.AUTO
    segmentation_method: SegmentationMethod = SegmentationMethod.AUTO
    lbo_backend: LBOBackend = LBOBackend.AUTO

    # --- Atlas ---
    atlas_name: str = "Schaefer2018"
    atlas_desc: str = "200Parcels7Networks"
    template: str = "MNI152NLin2009cAsym"
    template_resolution: int = 1

    # --- Feature extraction ---
    n_eigenvalues: int = Field(default=50, ge=5, le=500)
    hks_n_timescales: int = Field(default=16, ge=4, le=128)
    wks_n_scales: int = Field(default=100, ge=10, le=500)
    subsegmentation: bool = True

    # --- Output control ---
    save_nifti: bool = True
    save_gifti: bool = True
    save_pointclouds: bool = True

    # --- Resource limits ---
    max_vram_gb: Optional[float] = None
    max_ram_gb: Optional[float] = None
    n_parallel: int = Field(default=1, ge=1, le=64)
    device: str = "cuda"

    # --- Checkpointing ---
    resume: bool = True  # skip steps whose outputs already exist

    @field_validator("input_dir")
    @classmethod
    def _validate_input_dir(cls, v: Path) -> Path:
        v = Path(v).expanduser().resolve()
        if not v.exists():
            raise ValueError(f"Input directory does not exist: {v}")
        return v

    @field_validator("output_dir")
    @classmethod
    def _validate_output_dir(cls, v: Path) -> Path:
        v = Path(v).expanduser().resolve()
        v.mkdir(parents=True, exist_ok=True)
        return v

    @model_validator(mode="after")
    def _resolve_auto_resources(self) -> "BCSConfig":
        """Fill in hardware limits from system probing when set to None."""
        import psutil

        if self.max_ram_gb is None:
            total_ram_gb = psutil.virtual_memory().total / (1024**3)
            self.max_ram_gb = round(total_ram_gb * 0.80, 1)

        if self.max_vram_gb is None and self.device.startswith("cuda"):
            try:
                import torch
                if torch.cuda.is_available():
                    dev_idx = 0
                    if ":" in self.device:
                        dev_idx = int(self.device.split(":")[1])
                    props = torch.cuda.get_device_properties(dev_idx)
                    # CRITICAL: .total_memory, NOT .total_mem
                    self.max_vram_gb = round(props.total_memory / (1024**3), 1)
            except ImportError:
                self.device = "cpu"

        # Auto-scale parallelism: ~8 GB RAM per subject process
        if self.n_parallel == 1 and self.max_ram_gb and self.max_ram_gb > 24:
            suggested = max(1, int(self.max_ram_gb // 10))
            cpu_count = os.cpu_count() or 1
            self.n_parallel = min(suggested, cpu_count)

        return self

    def subject_output_dir(self, subject_id: str) -> Path:
        """Return the BIDS-derivatives directory for one subject."""
        d = self.output_dir / subject_id / "anat"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def subject_pc_dir(self, subject_id: str) -> Path:
        """Return point cloud output directory for one subject."""
        d = self.output_dir / subject_id / "pointclouds"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def subject_stats_dir(self, subject_id: str) -> Path:
        """Return stats output directory for one subject."""
        d = self.output_dir / subject_id / "stats"
        d.mkdir(parents=True, exist_ok=True)
        return d
