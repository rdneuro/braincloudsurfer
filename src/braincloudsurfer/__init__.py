"""BrainCloudSurfer: GPU-accelerated, contrast-agnostic neuroimaging via point clouds.

A pipeline that replicates FreeSurfer's recon-all output from *any* MRI contrast
(T1, T2, FLAIR, STIR, PD, etc.) in under 2 minutes on a single GPU, using:
  - SynthSeg for contrast-agnostic segmentation
  - SynthStrip / HD-BET for brain extraction
  - SynthMorph / UniGradICON / ANTs for registration
  - Marching cubes + LBO spectral descriptors on point clouds
"""

__version__ = "0.1.0"
__author__ = "Rodrigo Debona"

# Lazy public API — heavy imports happen only when accessed
def __getattr__(name: str):
    if name == "BCSPipeline":
        from .pipeline import BCSPipeline
        return BCSPipeline
    if name == "BCSConfig":
        from .config import BCSConfig
        return BCSConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["BCSPipeline", "BCSConfig", "__version__"]
