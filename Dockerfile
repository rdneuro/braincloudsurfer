# =============================================================================
# BrainCloudSurfer Dockerfile
# Multi-stage build: CUDA runtime + FreeSurfer Synth* tools + BrainCloudSurfer
#
# Build:
#   docker build -t rdneuro/braincloudsurfer:0.1.0 .
#   docker build -t rdneuro/braincloudsurfer:0.1.0-cpu --build-arg BASE_IMAGE=ubuntu:24.04 .
#
# Run:
#   docker run --gpus all -v /data:/data rdneuro/braincloudsurfer:0.1.0 \
#       bcs run -i /data/bids -o /data/derivatives/bcs
#
# Interactive:
#   docker run --gpus all -it -v /data:/data rdneuro/braincloudsurfer:0.1.0 bash
# =============================================================================

# ---------------------------------------------------------------------------
# Stage 1: Builder — install Python deps in a venv to keep final image lean
# ---------------------------------------------------------------------------
ARG BASE_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu24.04
FROM ${BASE_IMAGE} AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3-pip \
        git wget curl ca-certificates \
        # Build deps for some pip packages (h5py, robust-laplacian, etc.)
        python3.12-dev gcc g++ gfortran \
        libhdf5-dev libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# Create a virtual environment (avoids --break-system-packages headaches)
RUN python3.12 -m venv /opt/bcs-venv
ENV PATH="/opt/bcs-venv/bin:$PATH"
ENV VIRTUAL_ENV="/opt/bcs-venv"

# Upgrade pip and install build tools
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install PyTorch (CUDA 12.4) — pinned for reproducibility
RUN pip install --no-cache-dir \
        torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# Install BrainCloudSurfer with all optional deps
COPY . /tmp/braincloudsurfer
WORKDIR /tmp/braincloudsurfer

# Core + GPU + scientific deps (split for better layer caching)
RUN pip install --no-cache-dir \
        numpy scipy nibabel nilearn templateflow \
        scikit-image trimesh h5py rich psutil click pydantic

RUN pip install --no-cache-dir \
        dipy antspyx lapy robust-laplacian open3d

# Install BrainCloudSurfer itself
RUN pip install --no-cache-dir .

# Verify installation
RUN bcs --version

# ---------------------------------------------------------------------------
# Stage 2: FreeSurfer Synth* tools (lightweight extraction from FS container)
# ---------------------------------------------------------------------------
FROM freesurfer/synthstrip:1.8 AS synthstrip
FROM freesurfer/synthmorph:4 AS synthmorph

# ---------------------------------------------------------------------------
# Stage 3: Final runtime image
# ---------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS runtime

LABEL maintainer="Rodrigo Debona <rdneuro@github.com>"
LABEL org.opencontainers.image.title="BrainCloudSurfer"
LABEL org.opencontainers.image.description="GPU-accelerated, contrast-agnostic neuroimaging pipeline using point clouds"
LABEL org.opencontainers.image.version="0.1.0"
LABEL org.opencontainers.image.source="https://github.com/rdneuro/braincloudsurfer"
LABEL org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Runtime system dependencies only (no compilers)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv \
        libgomp1 libhdf5-103-1t64 libopenblas0 \
        # For ANTs and FreeSurfer binaries
        libglu1-mesa libxi6 libxmu6 libxt6 \
        # Misc
        ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# Copy the virtual environment from builder
COPY --from=builder /opt/bcs-venv /opt/bcs-venv
ENV PATH="/opt/bcs-venv/bin:$PATH"
ENV VIRTUAL_ENV="/opt/bcs-venv"

# Copy FreeSurfer Synth* binaries (minimal, no full FS install)
# SynthStrip
COPY --from=synthstrip /freesurfer/bin/mri_synthstrip /usr/local/bin/
COPY --from=synthstrip /freesurfer/python/packages /opt/fs-python/packages
# SynthMorph
COPY --from=synthmorph /freesurfer/bin/mri_synthmorph /usr/local/bin/
# SynthSeg (bundled with FreeSurfer, use the Python package instead)
# The Python API is installed via pip as part of the FreeSurfer Python tools

# FreeSurfer environment variables (minimal, for Synth* tools)
ENV FREESURFER_HOME="/usr/local/freesurfer"
ENV PYTHONPATH="/opt/fs-python/packages:${PYTHONPATH}"

# Create a non-root user for security
RUN useradd -m -s /bin/bash bcsuser
USER bcsuser
WORKDIR /home/bcsuser

# Smoke test
RUN bcs --version && python3.12 -c "import braincloudsurfer; print(braincloudsurfer.__version__)"

# Default entrypoint: the BCS CLI
ENTRYPOINT ["bcs"]
CMD ["--help"]

# ---------------------------------------------------------------------------
# Usage examples:
#
# Process a BIDS dataset (GPU):
#   docker run --gpus all \
#       -v /path/to/bids:/data/input:ro \
#       -v /path/to/output:/data/output \
#       rdneuro/braincloudsurfer:0.1.0 \
#       run -i /data/input -o /data/output
#
# Single subject, specific contrast:
#   docker run --gpus all \
#       -v /data:/data \
#       rdneuro/braincloudsurfer:0.1.0 \
#       run -i /data/bids -o /data/deriv -p sub-01 --contrast flair
#
# CPU-only mode:
#   docker run \
#       -v /data:/data \
#       rdneuro/braincloudsurfer:0.1.0 \
#       run -i /data/bids -o /data/deriv --device cpu
#
# Interactive shell:
#   docker run --gpus all -it --entrypoint bash \
#       -v /data:/data \
#       rdneuro/braincloudsurfer:0.1.0
#
# Check dependencies:
#   docker run rdneuro/braincloudsurfer:0.1.0 info
# ---------------------------------------------------------------------------
