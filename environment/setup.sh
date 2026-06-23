#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  python -m pip install uv
fi

uv pip install --system \
  "torch>=2.4" \
  "transformers>=4.52" \
  "accelerate>=0.33" \
  "sentence-transformers>=3.0" \
  "datasets>=2.20" \
  "huggingface-hub>=0.24" \
  "pandas>=2.2" \
  "pyarrow>=16.0" \
  "rapidfuzz>=3.9" \
  "scikit-learn>=1.5" \
  "numpy>=1.26" \
  "einops>=0.8"
