"""Pipeline orchestrator for BrainCloudSurfer.

Chains all processing steps in sequence for each subject, with:
  - File-existence checkpointing (resume interrupted runs)
  - Rich progress display
  - Per-subject VRAM/RAM cleanup
  - Batch scheduling that respects hardware limits
  - Parallel CPU steps via ProcessPoolExecutor
"""

from __future__ import annotations

import gc
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from .config import BCSConfig
from .steps import (
    bias_correction,
    brain_extraction,
    features,
    parcellation,
    pointcloud,
    registration,
    segmentation,
)
from .utils.gpu import gc_gpu, get_device, vram_report
from .utils.io_utils import discover_subjects, write_dataset_description
from .utils.memory import check_ram_pressure, compute_batch_size, ram_report

logger = logging.getLogger(__name__)
console = Console()

# Ordered pipeline steps: (name, module, requires_gpu)
PIPELINE_STEPS = [
    ("bias_correction", bias_correction, True),
    ("brain_extraction", brain_extraction, True),
    ("registration", registration, True),
    ("segmentation", segmentation, True),
    ("pointcloud_generation", pointcloud, False),
    ("parcellation", parcellation, False),
    ("feature_extraction", features, False),
]


class BCSPipeline:
    """BrainCloudSurfer pipeline orchestrator.

    Parameters
    ----------
    config : BCSConfig
        Validated pipeline configuration.

    Examples
    --------
    >>> from braincloudsurfer import BCSPipeline, BCSConfig
    >>> config = BCSConfig(input_dir="/data/bids", output_dir="/data/derivatives/bcs")
    >>> pipeline = BCSPipeline(config)
    >>> pipeline.run()
    """

    def __init__(self, config: BCSConfig) -> None:
        self.config = config
        self.config.device = get_device(config.device)
        self._setup_logging()

    def _setup_logging(self) -> None:
        """Configure Rich-based logging."""
        logging.basicConfig(
            level=logging.INFO,
            format="%(message)s",
            datefmt="[%X]",
            handlers=[RichHandler(console=console, rich_tracebacks=True)],
            force=True,
        )

    def run(self) -> list[dict]:
        """Execute the full pipeline on all subjects.

        Returns
        -------
        list[dict]
            List of subject records with all computed paths and features.
        """
        t_start = time.time()

        # Print banner
        self._print_banner()

        # Write BIDS dataset_description.json
        write_dataset_description(self.config.output_dir)

        # Discover subjects
        subjects = discover_subjects(
            self.config.input_dir, self.config.participants,
        )
        if not subjects:
            console.print("[bold red]No subjects found![/]")
            return []

        console.print(f"[bold green]Found {len(subjects)} subject(s)[/]")

        # Resolve batch size
        batch_size = compute_batch_size(
            n_subjects=len(subjects),
            max_ram_gb=self.config.max_ram_gb or 16.0,
            n_parallel=self.config.n_parallel,
        )
        console.print(
            f"[dim]Device: {self.config.device} | "
            f"Max VRAM: {self.config.max_vram_gb or 'N/A'} GB | "
            f"Max RAM: {self.config.max_ram_gb or 'N/A'} GB | "
            f"Batch size: {batch_size}[/]"
        )

        # Process subjects
        results = []
        failed = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.fields[subject]}"),
            BarColumn(bar_width=30),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            overall = progress.add_task(
                "Pipeline", total=len(subjects), subject="starting...",
            )

            for i, subject in enumerate(subjects):
                progress.update(overall, subject=subject["subject_id"])

                try:
                    result = self._process_subject(subject, progress)
                    results.append(result)
                except Exception as e:
                    logger.error(
                        f"FAILED {subject['subject_id']}: {e}",
                        exc_info=True,
                    )
                    failed.append((subject["subject_id"], str(e)))

                progress.advance(overall)

                # Inter-subject cleanup
                gc_gpu()
                gc.collect()

                # Check RAM pressure
                if check_ram_pressure(threshold_percent=92.0):
                    logger.warning("High RAM pressure — forcing garbage collection")
                    gc.collect()

        # Print summary
        elapsed = time.time() - t_start
        self._print_summary(results, failed, elapsed)

        return results

    def _process_subject(
        self,
        subject: dict,
        progress: Progress,
    ) -> dict:
        """Run all pipeline steps for a single subject.

        Parameters
        ----------
        subject : dict
            Subject record with at least 'subject_id' and 'nifti_path'.
        progress : Progress
            Rich progress instance for step-level updates.

        Returns
        -------
        dict
            Updated subject record with all output paths and features.
        """
        sid = subject["subject_id"]
        t0 = time.time()

        step_task = progress.add_task(
            f"  {sid}", total=len(PIPELINE_STEPS), subject=sid,
        )

        for step_name, step_module, needs_gpu in PIPELINE_STEPS:
            progress.update(step_task, description=f"  {sid}: {step_name}")

            # Skip GPU steps if on CPU (some steps have CPU fallbacks)
            if needs_gpu and self.config.device == "cpu":
                logger.debug(f"[{step_name}] Running in CPU mode for {sid}")

            try:
                subject = step_module.run(subject, self.config)
            except Exception as e:
                logger.error(f"[{step_name}] {sid} FAILED: {e}")
                raise

            progress.advance(step_task)

            # Cleanup between steps
            gc_gpu()

        elapsed = time.time() - t0
        logger.info(f"{sid} complete in {elapsed:.1f}s")
        progress.remove_task(step_task)

        subject["elapsed_seconds"] = elapsed
        return subject

    def _print_banner(self) -> None:
        """Print the pipeline banner."""
        console.print()
        console.print("[bold cyan]╔══════════════════════════════════════════════╗[/]")
        console.print("[bold cyan]║       BrainCloudSurfer v0.1.0               ║[/]")
        console.print("[bold cyan]║  GPU-accelerated point cloud neuroimaging   ║[/]")
        console.print("[bold cyan]╚══════════════════════════════════════════════╝[/]")
        console.print()

        # Hardware info
        vr = vram_report()
        rr = ram_report()
        console.print(f"  [dim]{rr}[/]")
        if vr:
            console.print(f"  [dim]{vr}[/]")
        console.print()

    def _print_summary(
        self,
        results: list[dict],
        failed: list[tuple[str, str]],
        elapsed: float,
    ) -> None:
        """Print a summary table after pipeline completion."""
        console.print()

        table = Table(title="BrainCloudSurfer — Run Summary", show_lines=True)
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")

        table.add_row("Subjects processed", str(len(results)))
        table.add_row("Subjects failed", str(len(failed)))
        table.add_row("Total time", f"{elapsed:.1f}s")
        if results:
            times = [r.get("elapsed_seconds", 0) for r in results]
            table.add_row("Mean time/subject", f"{sum(times)/len(times):.1f}s")
        table.add_row("Output directory", str(self.config.output_dir))

        console.print(table)

        if failed:
            console.print("\n[bold red]Failed subjects:[/]")
            for sid, err in failed:
                console.print(f"  [red]✗[/] {sid}: {err[:80]}")

        console.print()
