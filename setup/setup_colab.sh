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
# Three things differ from upstream's one-line "pip install git+...":
#
#  a) CHANGED: a CUDA 12 compiler. PyTorch 2.4 was built with CUDA 12.4, and
#     torch.utils.cpp_extension refuses to compile with a different MAJOR
#     version. Colab's GPU image (Ubuntu 24.04) now ships CUDA 13.0, so a CUDA
#     12 compiler is installed next to it from NVIDIA's apt repository (already
#     configured on Colab) and used only for this build. NVIDIA has no 12.4
#     packages for Ubuntu 24.04; 12.6 is used (a different MINOR version only
#     gives a warning).
#  b) CHANGED: "#include <cstdint>" is added to cuda_rasterizer/rasterizer_impl.h.
#     The file uses uint32_t and std::uintptr_t without that include; older gcc
#     versions pulled it in indirectly, gcc 13 (Colab) does not.
#  c) CHANGED: --no-build-isolation. setup.py imports torch, and pip >= 25.3
#     builds every package in an isolated environment without torch.
#
# The pinned commit is the latest one at the time this project was set up.

RASTERIZER_URL="https://github.com/graphdeco-inria/diff-gaussian-rasterization"
RASTERIZER_COMMIT="59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d"
RASTERIZER_BUILD_DIR="/content/diff-gaussian-rasterization-build"

run_as_root() {
    if [ "$(id -u)" -eq 0 ]; then "$@"; else sudo "$@"; fi
}

cuda_major_version_of() {
    "$1/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p'
}

TORCH_CUDA="$("${PY}" -c 'import torch; print(torch.version.cuda)')"
TORCH_CUDA_MAJOR="${TORCH_CUDA%%.*}"
echo "==> PyTorch was built with CUDA ${TORCH_CUDA}; looking for a CUDA ${TORCH_CUDA_MAJOR}.x compiler"

# a1) Use an installed CUDA toolkit with the right major version, if there is one.
BUILD_CUDA_HOME=""
for candidate in /usr/local/cuda /usr/local/cuda-"${TORCH_CUDA_MAJOR}".*; do
    if [ -x "${candidate}/bin/nvcc" ] && [ "$(cuda_major_version_of "${candidate}")" = "${TORCH_CUDA_MAJOR}" ]; then
        BUILD_CUDA_HOME="${candidate}"
        break
    fi
done

# a2) Otherwise install the compiler, runtime headers and CUB/Thrust headers.
if [ -z "${BUILD_CUDA_HOME}" ]; then
    echo "==> No CUDA ${TORCH_CUDA_MAJOR}.x compiler found; installing one from NVIDIA's apt repository"
    run_as_root apt-get update -qq
    for minor in 6 8 5 9; do
        version="${TORCH_CUDA_MAJOR}-${minor}"
        if apt-cache show "cuda-nvcc-${version}" >/dev/null 2>&1; then
            run_as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
                "cuda-nvcc-${version}" "cuda-cudart-dev-${version}" "cuda-cccl-${version}"
            BUILD_CUDA_HOME="/usr/local/cuda-${TORCH_CUDA_MAJOR}.${minor}"
            break
        fi
    done
fi

if [ -z "${BUILD_CUDA_HOME}" ] || [ ! -x "${BUILD_CUDA_HOME}/bin/nvcc" ]; then
    echo "ERROR: could not find or install a CUDA ${TORCH_CUDA_MAJOR}.x compiler (see README section 13)." >&2
    exit 1
fi
echo "==> Building with $("${BUILD_CUDA_HOME}/bin/nvcc" --version | grep release) from ${BUILD_CUDA_HOME}"

# b) Source at the pinned commit, plus the missing include.
rm -rf "${RASTERIZER_BUILD_DIR}"
git clone --quiet "${RASTERIZER_URL}" "${RASTERIZER_BUILD_DIR}"
git -C "${RASTERIZER_BUILD_DIR}" checkout --quiet "${RASTERIZER_COMMIT}"
git -C "${RASTERIZER_BUILD_DIR}" submodule update --quiet --init --recursive   # third_party/glm
RASTERIZER_HEADER="${RASTERIZER_BUILD_DIR}/cuda_rasterizer/rasterizer_impl.h"
if ! grep -q '#include <cstdint>' "${RASTERIZER_HEADER}"; then
    sed -i '0,/#include <iostream>/s//#include <cstdint>\n#include <iostream>/' "${RASTERIZER_HEADER}"
fi

# c) Build for this GPU only (e.g. 7.5 on a T4), with the CUDA 12 compiler.
echo "==> Building diff-gaussian-rasterization (compiles CUDA code, ~3-5 min)"
CUDA_HOME="${BUILD_CUDA_HOME}" \
PATH="${BUILD_CUDA_HOME}/bin:${PATH}" \
TORCH_CUDA_ARCH_LIST="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)" \
    ${PIP} install --no-build-isolation "${RASTERIZER_BUILD_DIR}"

# --- 5. Verify --------------------------------------------------------------

echo "==> Checking that all required modules import"
"${PY}" "${REPO_ROOT}/scripts/collect_environment.py" --check-only

touch "${SETUP_DONE_MARKER}"

echo
echo "Setup finished. Run project scripts with:"
echo "    ${PY} scripts/<script>.py"
