"""Command-line interface for BrainCloudSurfer.

Entry points:
  braincloudsurfer run [OPTIONS]    — full pipeline
  braincloudsurfer info              — print hardware + dependency info
  bcs run [OPTIONS]                 — shorthand alias

All flags map 1:1 to BCSConfig fields.
"""

from __future__ import annotations

import sys
from pathlib import Path

import click

from . import __version__


# ---------------------------------------------------------------------------
# Main group
# ---------------------------------------------------------------------------

@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, "-V", "--version")
def main():
    """BrainCloudSurfer — GPU-accelerated, contrast-agnostic brain MRI processing."""
    pass


# ---------------------------------------------------------------------------
# `run` command
# ---------------------------------------------------------------------------

@main.command()
# --- Required paths ---
@click.option(
    "-i", "--input-dir", required=True, type=click.Path(exists=True),
    help="Input directory (BIDS layout or flat dir of NIfTI files).",
)
@click.option(
    "-o", "--output-dir", default="derivatives/braincloudsurfer",
    type=click.Path(), show_default=True,
    help="Output directory (BIDS derivatives layout).",
)
# --- Subject selection ---
@click.option(
    "--participant-label", "-p", multiple=True, default=None,
    help="Subject label(s) to process (e.g. sub-01). Repeatable. Default: all.",
)
# --- Contrast ---
@click.option(
    "--contrast", type=click.Choice(
        ["auto", "t1w", "t2w", "flair", "stir", "pd", "other"],
        case_sensitive=False,
    ), default="auto", show_default=True,
    help="MRI contrast type. 'auto' detects from BIDS metadata.",
)
# --- Processing methods ---
@click.option(
    "--bias-method", type=click.Choice(
        ["auto", "deepn4", "n4itk", "skip"], case_sensitive=False,
    ), default="auto", show_default=True,
    help="Bias correction method. 'auto' uses DeepN4 for T1, N4ITK otherwise.",
)
@click.option(
    "--extraction-method", type=click.Choice(
        ["auto", "synthstrip", "hdbet", "deepbet"], case_sensitive=False,
    ), default="auto", show_default=True,
    help="Brain extraction method.",
)
@click.option(
    "--registration-method", type=click.Choice(
        ["auto", "synthmorph", "unigradicon", "ants"], case_sensitive=False,
    ), default="auto", show_default=True,
    help="Registration to MNI method.",
)
@click.option(
    "--segmentation-method", type=click.Choice(
        ["auto", "synthseg"], case_sensitive=False,
    ), default="auto", show_default=True,
    help="Segmentation method.",
)
@click.option(
    "--lbo-backend", type=click.Choice(
        ["auto", "lapy", "robust_laplacian"], case_sensitive=False,
    ), default="auto", show_default=True,
    help="LBO computation backend.",
)
# --- Atlas ---
@click.option(
    "--atlas", default="Schaefer2018", show_default=True,
    help="Atlas name for cortical parcellation (templateflow ID).",
)
@click.option(
    "--atlas-desc", default="200Parcels7Networks", show_default=True,
    help="Atlas description/variant.",
)
@click.option(
    "--template", default="MNI152NLin2009cAsym", show_default=True,
    help="Reference template space.",
)
@click.option(
    "--template-resolution", type=int, default=1, show_default=True,
    help="Template resolution in mm.",
)
# --- Feature extraction ---
@click.option(
    "--n-eigenvalues", type=int, default=50, show_default=True,
    help="Number of LBO eigenvalues per surface [5-500].",
)
@click.option(
    "--hks-timescales", type=int, default=16, show_default=True,
    help="Number of HKS time scales.",
)
@click.option(
    "--wks-scales", type=int, default=100, show_default=True,
    help="Number of WKS energy levels.",
)
@click.option(
    "--no-subsegm", is_flag=True, default=False,
    help="Disable nuclei-level subcortical subsegmentation.",
)
# --- Output control ---
@click.option("--no-nifti", is_flag=True, help="Suppress NIfTI output.")
@click.option("--no-gifti", is_flag=True, help="Suppress GIfTI surface output.")
@click.option("--no-pcs", is_flag=True, help="Suppress point cloud (H5) output.")
# --- Resource limits ---
@click.option(
    "--max-vram", type=float, default=None,
    help="Max GPU VRAM in GB (default: auto-detect).",
)
@click.option(
    "--max-ram", type=float, default=None,
    help="Max system RAM in GB (default: 80%% of total).",
)
@click.option(
    "--n-parallel", "-j", type=int, default=1, show_default=True,
    help="Number of subjects to process in parallel.",
)
@click.option(
    "--device", type=str, default="cuda", show_default=True,
    help="Compute device ('cuda', 'cuda:0', 'cpu').",
)
# --- Checkpointing ---
@click.option(
    "--no-resume", is_flag=True, default=False,
    help="Force reprocessing even if outputs exist.",
)
def run(
    input_dir, output_dir, participant_label, contrast,
    bias_method, extraction_method, registration_method,
    segmentation_method, lbo_backend,
    atlas, atlas_desc, template, template_resolution,
    n_eigenvalues, hks_timescales, wks_scales, no_subsegm,
    no_nifti, no_gifti, no_pcs,
    max_vram, max_ram, n_parallel, device,
    no_resume,
):
    """Run the BrainCloudSurfer pipeline on one or more subjects."""
    from .config import BCSConfig
    from .pipeline import BCSPipeline

    # Build config from CLI args
    participants = list(participant_label) if participant_label else None

    config = BCSConfig(
        input_dir=Path(input_dir),
        output_dir=Path(output_dir),
        participants=participants,
        contrast=contrast,
        bias_method=bias_method,
        extraction_method=extraction_method,
        registration_method=registration_method,
        segmentation_method=segmentation_method,
        lbo_backend=lbo_backend,
        atlas_name=atlas,
        atlas_desc=atlas_desc,
        template=template,
        template_resolution=template_resolution,
        n_eigenvalues=n_eigenvalues,
        hks_n_timescales=hks_timescales,
        wks_n_scales=wks_scales,
        subsegmentation=not no_subsegm,
        save_nifti=not no_nifti,
        save_gifti=not no_gifti,
        save_pointclouds=not no_pcs,
        max_vram_gb=max_vram,
        max_ram_gb=max_ram,
        n_parallel=n_parallel,
        device=device,
        resume=not no_resume,
    )

    pipeline = BCSPipeline(config)
    results = pipeline.run()

    n_ok = len(results)
    if n_ok == 0:
        sys.exit(1)


# ---------------------------------------------------------------------------
# `info` command
# ---------------------------------------------------------------------------

@main.command()
def info():
    """Print hardware info and check dependency availability."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    console.print(f"\n[bold]BrainCloudSurfer v{__version__}[/]\n")

    # Hardware
    from .utils.gpu import vram_report
    from .utils.memory import ram_report

    rr = ram_report()
    console.print(f"  RAM: {rr.total_gb:.1f} GB total, {rr.available_gb:.1f} GB available")

    vr = vram_report()
    if vr:
        console.print(f"  GPU: {vr.total_gb:.1f} GB VRAM total, {vr.free_gb:.1f} GB free")
        try:
            import torch
            console.print(f"  CUDA: {torch.version.cuda}")
            console.print(f"  PyTorch: {torch.__version__}")
        except ImportError:
            pass
    else:
        console.print("  GPU: [yellow]not available[/]")

    # Dependencies
    table = Table(title="\nDependency Status")
    table.add_column("Package", style="bold")
    table.add_column("Status")
    table.add_column("Version")

    deps = [
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("nibabel", "nibabel"),
        ("nilearn", "nilearn"),
        ("templateflow", "templateflow"),
        ("scikit-image", "skimage"),
        ("trimesh", "trimesh"),
        ("h5py", "h5py"),
        ("rich", "rich"),
        ("pydantic", "pydantic"),
        ("torch", "torch"),
        ("dipy", "dipy"),
        ("antspyx", "ants"),
        ("lapy", "lapy"),
        ("robust-laplacian", "robust_laplacian"),
        ("open3d", "open3d"),
    ]

    for name, module in deps:
        try:
            mod = __import__(module)
            ver = getattr(mod, "__version__", "?")
            table.add_row(name, "[green]✓[/]", ver)
        except ImportError:
            table.add_row(name, "[red]✗[/]", "not installed")

    console.print(table)

    # External tools
    import shutil
    console.print("\n[bold]External Tools[/]")
    tools = ["mri_synthseg", "mri_synthstrip", "mri_synthmorph", "unigradicon-register"]
    for tool in tools:
        found = shutil.which(tool)
        if found:
            console.print(f"  [green]✓[/] {tool}: {found}")
        else:
            console.print(f"  [yellow]✗[/] {tool}: not found in PATH")

    console.print()


# ---------------------------------------------------------------------------
# Allow `python -m braincloudsurfer`
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
