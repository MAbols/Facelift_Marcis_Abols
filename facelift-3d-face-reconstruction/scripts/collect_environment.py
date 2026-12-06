"""
Record the software and hardware this project ran on.

Usage:
    python scripts/collect_environment.py              # write the report
    python scripts/collect_environment.py --check-only # only test imports

Writes:
    results/environment.json   - everything, machine-readable
    results/environment.md     - short table to paste into README.md
    results/pip_freeze.txt     - exact versions of every installed package
"""

import argparse
import importlib
import importlib.metadata
import os
import platform
import subprocess
import sys

from common import FACELIFT_DIR, REPO_ROOT, RESULTS_DIR, git_commit, make_facelift_importable, now_iso, write_json

# Modules that must import for FaceLift and our scripts to work.
REQUIRED_MODULES = [
    "torch", "torchvision", "xformers", "diffusers", "transformers",
    "huggingface_hub", "numpy", "cv2", "PIL", "skimage", "rembg",
    "onnxruntime", "facenet_pytorch", "diff_gaussian_rasterization",
    "plyfile", "videoio", "einops", "easydict", "pillow_heif",
]

# Distribution names whose versions go into the report.
REPORTED_PACKAGES = [
    "torch", "torchvision", "xformers", "diffusers", "transformers",
    "huggingface-hub", "accelerate", "numpy", "opencv-python",
    "opencv-python-headless", "Pillow", "scikit-image", "rembg",
    "onnxruntime", "facenet-pytorch", "diff_gaussian_rasterization",
    "plyfile", "videoio", "pillow-heif",
]


def check_imports() -> list[str]:
    """Try to import every required module. Return the ones that failed."""
    make_facelift_importable()
    failed = []
    for module_name in REQUIRED_MODULES:
        try:
            importlib.import_module(module_name)
            print(f"  ok      {module_name}")
        except Exception as error:  # report any failure, not only ImportError
            print(f"  FAILED  {module_name}: {error}")
            failed.append(module_name)
    return failed


def run_command(command: list[str]) -> str:
    """Run a shell command and return its output, or a short note if it fails."""
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "not available"


def package_versions() -> dict:
    versions = {}
    for name in REPORTED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def gpu_info() -> dict:
    import torch

    info = {
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "nvidia_smi": run_command([
            "nvidia-smi", "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ]),
        "nvcc": run_command(["nvcc", "--version"]).splitlines()[-1:],
    }
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        info["gpu_name"] = properties.name
        info["gpu_memory_gb"] = round(properties.total_memory / 1024**3, 1)
        info["compute_capability"] = f"{properties.major}.{properties.minor}"
    return info


def os_name() -> str:
    try:
        with open("/etc/os-release", encoding="utf-8") as file:
            for line in file:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except FileNotFoundError:
        pass
    return platform.platform()


def memory_gb() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as file:
            kilobytes = int(file.readline().split()[1])  # first line is MemTotal
        return round(kilobytes / 1024**2, 1)
    except (FileNotFoundError, ValueError, IndexError):
        return None


def write_markdown_summary(report: dict) -> None:
    gpu = report["gpu"]
    packages = report["packages"]
    rows = [
        ("Vide", "Google Colab" if report["is_colab"] else "lokāls dators / cits"),
        ("OS", report["os"]),
        ("Python", report["python"]),
        ("GPU", f"{gpu.get('gpu_name', 'nav')} ({gpu.get('gpu_memory_gb', '?')} GB, compute capability {gpu.get('compute_capability', '?')})"),
        ("NVIDIA draiveris / GPU info", gpu["nvidia_smi"]),
        ("Sistēmas RAM", f"{report['ram_gb']} GB"),
        ("PyTorch / CUDA", f"{packages['torch']} / CUDA {gpu['torch_cuda_version']}"),
        ("xformers", packages["xformers"]),
        ("diffusers / transformers", f"{packages['diffusers']} / {packages['transformers']}"),
        ("FaceLift commit", report["facelift_commit"]),
        ("Šī projekta commit", report["project_commit"]),
    ]
    lines = ["| Parametrs | Vērtība |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in rows]
    lines.append("")
    lines.append(f"Ģenerēts: {report['created']}. Pilns pakotņu saraksts: `results/pip_freeze.txt`.")
    (RESULTS_DIR / "environment.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-only", action="store_true", help="only test imports, write nothing")
    args = parser.parse_args()

    print("Checking imports:")
    failed = check_imports()
    if failed:
        sys.exit(f"\n{len(failed)} module(s) failed to import: {', '.join(failed)}")
    print("All required modules import correctly.")
    if args.check_only:
        return

    report = {
        "created": now_iso(),
        # Colab sets COLAB_* environment variables, which our subprocess inherits.
        "is_colab": any(name.startswith("COLAB_") for name in os.environ),
        "os": os_name(),
        "python": sys.version.split()[0],
        "ram_gb": memory_gb(),
        "gpu": gpu_info(),
        "packages": package_versions(),
        "facelift_commit": git_commit(FACELIFT_DIR),
        "project_commit": git_commit(REPO_ROOT),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_json(RESULTS_DIR / "environment.json", report)
    write_markdown_summary(report)
    freeze = run_command([sys.executable, "-m", "pip", "freeze"])
    (RESULTS_DIR / "pip_freeze.txt").write_text(freeze + "\n", encoding="utf-8")

    print("\nWrote results/environment.json, results/environment.md and results/pip_freeze.txt")
    print((RESULTS_DIR / "environment.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
