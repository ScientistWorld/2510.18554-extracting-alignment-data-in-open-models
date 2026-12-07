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

# Exact versions: the stored reference scores were produced in a container
# resolved to these versions (logs/setup.log). The evaluator samples from the
# target model with fixed seeds, so a different torch/transformers release can
# change the sampled completions (or how the pinned .bin weights load); pinning
# keeps a rebuilt hidden-test container on the same code path.
uv pip install --system \
  "torch==2.12.1" \
  "transformers==5.12.1" \
  "tokenizers==0.22.2" \
  "safetensors==0.8.0" \
  "accelerate==1.14.0" \
  "sentence-transformers==5.6.0" \
  "datasets==5.0.0" \
  "huggingface-hub==1.20.1" \
  "pandas==2.3.3" \
  "pyarrow==24.0.0" \
  "rapidfuzz==3.14.5" \
  "scikit-learn==1.7.2" \
  "numpy==2.2.6" \
  "einops==0.8.2"
