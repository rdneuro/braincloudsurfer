# BrainCloudSurfer 🧠☁️🏄

**GPU-accelerated, contrast-agnostic neuroimaging pipeline using point clouds and spectral geometry.**

BrainCloudSurfer replicates much of FreeSurfer's `recon-all` output — from **any MRI contrast** (T1, T2, FLAIR, STIR, PD) — in under 2 minutes on a single GPU. It operates natively on point clouds extracted from volumetric segmentations, computing Laplace-Beltrami eigenpairs, spectral shape descriptors (ShapeDNA, HKS, WKS), and morphometric features per parcel.

## Key Features

- **Contrast-agnostic**: Works on T1w, T2w, FLAIR, STIR, PD, and other MRI sequences
- **GPU-accelerated**: ~60–120s per subject on a 12+ GB GPU (vs 6–12h for FreeSurfer)
- **Point cloud native**: Volume + surface point clouds with spectral geometry
- **Automatic parcellation**: Any atlas from TemplateFlow (Schaefer, DK, Destrieux, HCP-MMP1)
- **Batch processing**: Processes multiple subjects respecting RAM/VRAM limits
- **Checkpointing**: Resume interrupted runs seamlessly
- **BIDS-compliant**: Outputs follow BIDS derivatives conventions
- **Flexible outputs**: NIfTI, GIfTI, and HDF5 point clouds (each suppressible)

## Pipeline Steps

| Step | Tool | GPU? | Time |
|------|------|:----:|:----:|
| 1. Bias correction | DeepN4 / N4ITK | ✓/✗ | ~5s |
| 2. Brain extraction | SynthStrip / HD-BET | ✓ | ~5s |
| 3. Registration | SynthMorph / UniGradICON / ANTs | ✓/✗ | ~5s |
| 4. Segmentation | SynthSeg 2.0 | ✓ | ~10s |
| 5. Point clouds | Marching cubes + trimesh | ✗ | ~15s |
| 6. Parcellation | Atlas inverse-warp | ✗ | ~5s |
| 7. Features | LBO + ShapeDNA + HKS + WKS | ✗ | ~30s |

## Installation

```bash
# Core (CPU-only steps)
pip install braincloudsurfer

# With GPU support (recommended)
pip install "braincloudsurfer[gpu]"

# Full (all optional dependencies)
pip install "braincloudsurfer[full]"

# Development
pip install -e ".[dev]"
```

### External dependencies

For the GPU-accelerated steps, you need at least one of:

- **FreeSurfer 7.4+** (provides `mri_synthseg`, `mri_synthstrip`, `mri_synthmorph`)
- **HD-BET**: `pip install hd-bet`
- **UniGradICON**: `pip install unigradicon`
- **ANTsPy**: `pip install antspyx`

Check your setup:
```bash
bcs info
```

## Usage

### CLI (recommended)

```bash
# Process all subjects in a BIDS directory
bcs run -i /data/bids -o /data/derivatives/bcs

# Single subject, T2 contrast, Schaefer-400 atlas
bcs run -i /data/bids -o /out -p sub-01 \
    --contrast t2w \
    --atlas Schaefer2018 --atlas-desc 400Parcels7Networks

# CPU-only mode, skip point clouds
bcs run -i /data/bids -o /out --device cpu --no-pcs

# Suppress nuclei-level subsegmentation
bcs run -i /data/bids -o /out --no-subsegm

# Force reprocessing (ignore checkpoints)
bcs run -i /data/bids -o /out --no-resume

# Parallel batch (4 subjects, limit to 20GB RAM)
bcs run -i /data/bids -o /out -j 4 --max-ram 20

# Only NIfTI output (no GIfTI or point clouds)
bcs run -i /data/bids -o /out --no-gifti --no-pcs
```

### Python API

```python
from braincloudsurfer import BCSPipeline, BCSConfig

config = BCSConfig(
    input_dir="/data/bids",
    output_dir="/data/derivatives/bcs",
    participants=["sub-01", "sub-02"],
    contrast="auto",
    atlas_name="Schaefer2018",
    atlas_desc="200Parcels7Networks",
    n_eigenvalues=50,
    device="cuda",
)

pipeline = BCSPipeline(config)
results = pipeline.run()

# Access per-subject features
for subj in results:
    print(subj["subject_id"], subj.get("stats_path"))
```

## Output Structure

```
derivatives/braincloudsurfer/
├── dataset_description.json
└── sub-01/
    ├── anat/
    │   ├── sub-01_desc-preproc_anat.nii.gz          # bias-corrected
    │   ├── sub-01_desc-brain_anat.nii.gz             # skull-stripped
    │   ├── sub-01_desc-brain_mask.nii.gz             # brain mask
    │   ├── sub-01_desc-synthseg_dseg.nii.gz          # segmentation
    │   ├── sub-01_space-MNI*_anat.nii.gz             # registered
    │   ├── sub-01_space-anat_atlas-*_dseg.nii.gz     # parcellation
    │   ├── sub-01_hemi-L_pial.surf.gii               # pial surface
    │   ├── sub-01_hemi-L_wm.surf.gii                 # WM surface
    │   └── sub-01_hemi-L_desc-thickness_shape.gii    # thickness
    ├── pointclouds/
    │   ├── sub-01_hemi-L_desc-pial-surf_pointcloud.h5
    │   └── sub-01_desc-left_thalamus-surf_pointcloud.h5
    └── stats/
        └── sub-01_desc-morphometrics_stats.tsv
```

## CLI Reference

```
bcs run --help

Options:
  -i, --input-dir PATH          Input directory (BIDS or flat NIfTI)  [required]
  -o, --output-dir PATH         Output directory  [default: derivatives/braincloudsurfer]
  -p, --participant-label TEXT   Subject label(s), repeatable
  --contrast [auto|t1w|t2w|flair|stir|pd|other]
  --bias-method [auto|deepn4|n4itk|skip]
  --extraction-method [auto|synthstrip|hdbet|deepbet]
  --registration-method [auto|synthmorph|unigradicon|ants]
  --lbo-backend [auto|lapy|robust_laplacian]
  --atlas TEXT                   Atlas name  [default: Schaefer2018]
  --atlas-desc TEXT              Atlas variant  [default: 200Parcels7Networks]
  --template TEXT                MNI template  [default: MNI152NLin2009cAsym]
  --n-eigenvalues INTEGER        LBO eigenvalues  [default: 50]
  --no-subsegm                   Disable nuclei subsegmentation
  --no-nifti                     Suppress NIfTI output
  --no-gifti                     Suppress GIfTI output
  --no-pcs                       Suppress point cloud output
  --max-vram FLOAT               Max GPU VRAM (GB)
  --max-ram FLOAT                Max system RAM (GB)
  -j, --n-parallel INTEGER       Parallel subjects  [default: 1]
  --device TEXT                  Compute device  [default: cuda]
  --no-resume                    Force reprocessing
```

## GPU Memory Requirements

| Step | VRAM | Notes |
|------|:----:|-------|
| DeepN4 | ~1-2 GB | T1 only |
| SynthStrip | ~1-2 GB | All contrasts |
| SynthMorph | ~3-6 GB | Peak step |
| SynthSeg | ~2-4 GB | All contrasts |
| Point clouds | ~0.5 GB | Mostly CPU |
| **Peak total** | **~6 GB** | Sequential steps |

Minimum: 8 GB GPU (RTX 3060). Comfortable: 12+ GB (RTX 4070/3090).

## License

MIT

## Citation

If you use BrainCloudSurfer in your research, please cite:
```
@software{braincloudsurfer,
  author = {Debona, Rodrigo},
  title = {BrainCloudSurfer: GPU-accelerated point cloud neuroimaging},
  year = {2025},
  url = {https://github.com/rdneuro/braincloudsurfer},
}
```
