#!/usr/bin/env bash
#
# Set up everything FaceLift needs on a Google Colab GPU runtime.
#
# Usage (from the repository root):
#     bash setup/setup_colab.sh
#
# What it does:
#   1. Creates a separate Python 3.11 virtual environment, so Colab's own
#      pre-installed packages cannot clash with FaceLift's pinned versions.
#   2. Installs the same package versions as external/FaceLift/setup_env.sh
#      (see setup/requirements-colab.txt for the few deviations).
#   3. Builds the Gaussian splatting rasterizer (CUDA extension).
#   4. Checks that every module FaceLift imports can actually be imported.
#
# The model weights (~9.3 GB) are NOT downloaded here. FaceLift downloads
# them from HuggingFace (wlyu/OpenFaceLift) on the first reconstruction run.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-/content/facelift-venv}"
PYTHON_VERSION="3.11"

# Marker file written only when every step below succeeded; the notebook checks it.
SETUP_DONE_MARKER="${VENV_DIR}/.setup_complete"
rm -f "${SETUP_DONE_MARKER}"

echo "==> Repository: ${REPO_ROOT}"
echo "==> Virtual environment: ${VENV_DIR} (Python ${PYTHON_VERSION})"

# --- 0. Sanity checks -------------------------------------------------------

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: no NVIDIA GPU found. In Colab: Runtime > Change runtime type > T4 GPU." >&2
    exit 1
fi

if [ ! -f "${REPO_ROOT}/external/FaceLift/inference.py" ]; then
    echo "ERROR: external/FaceLift is empty. Run: git submodule update --init" >&2
    exit 1
fi

# --- 1. Python 3.11 virtual environment ------------------------------------
# uv downloads a standalone Python build if the system does not have 3.11.
# Upstream does not name a Python version; 3.11 is the newest one for which
# every pinned package (e.g. scikit-image 0.21.0) has prebuilt wheels.

python3 -m pip install --quiet uv
# --allow-existing: re-running this script after a failure reuses the
# environment (and the packages already downloaded) instead of erroring out.
python3 -m uv venv --python "${PYTHON_VERSION}" --seed --allow-existing "${VENV_DIR}"

PY="${VENV_DIR}/bin/python"
PIP="${PY} -m pip"

${PIP} install --quiet --upgrade pip setuptools wheel ninja

# --- 2. Pinned packages -----------------------------------------------------

echo "==> Installing pinned packages (this downloads ~3 GB, a few minutes)"
${PIP} install -r "${REPO_ROOT}/setup/requirements-colab.txt"

# Upstream installs facenet-pytorch without its dependencies, because its
# metadata asks for torch<2.3 although it works with torch 2.4.
${PIP} install facenet-pytorch==2.6.0 --no-deps

# --- 3. System dependency: ffmpeg (used to write turntable.mp4) -------------

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "==> Installing ffmpeg"
    sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg
fi

# --- 4. Gaussian splatting rasterizer (CUDA extension) ---------------------
# CHANGED: --no-build-isolation. The package's setup.py imports torch, and
# current pip versions build every package in an isolated environment that
# does not contain torch, so the upstream command fails with
# "No module named 'torch'".
# The pinned commit is the latest one at the time this project was set up.

# The CUDA compiler's major version must match the one PyTorch was built
# with (12.x), otherwise the build fails with a confusing error.
export PATH="/usr/local/cuda/bin:${PATH}"
NVCC_CUDA="$(nvcc --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')"
TORCH_CUDA="$("${PY}" -c 'import torch; print(torch.version.cuda)')"
echo "==> CUDA compiler: ${NVCC_CUDA}, PyTorch built with CUDA: ${TORCH_CUDA}"
if [ "${NVCC_CUDA%%.*}" != "${TORCH_CUDA%%.*}" ]; then
    echo "ERROR: CUDA major versions differ (nvcc ${NVCC_CUDA} vs PyTorch ${TORCH_CUDA})." >&2
    echo "       The rasterizer cannot be compiled; see README section 13." >&2
    exit 1
fi

echo "==> Building diff-gaussian-rasterization (compiles CUDA code, ~3-5 min)"
${PIP} install --no-build-isolation \
    "git+https://github.com/graphdeco-inria/diff-gaussian-rasterization@59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d"

# --- 5. Verify --------------------------------------------------------------

echo "==> Checking that all required modules import"
"${PY}" "${REPO_ROOT}/scripts/collect_environment.py" --check-only

touch "${SETUP_DONE_MARKER}"

echo
echo "Setup finished. Run project scripts with:"
echo "    ${PY} scripts/<script>.py"
