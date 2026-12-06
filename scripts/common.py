"""
Small helpers shared by the scripts in this folder.

Every path is built from the repository root, so the scripts work no matter
which directory they are started from and never depend on personal folders.
"""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FACELIFT_DIR = REPO_ROOT / "external" / "FaceLift"

RAW_PHOTOS_DIR = REPO_ROOT / "data" / "raw"
PREPARED_PHOTOS_DIR = REPO_ROOT / "data" / "prepared"
RESULTS_DIR = REPO_ROOT / "results"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


def make_facelift_importable() -> None:
    """Put the FaceLift checkout on sys.path so its modules can be imported."""
    if not (FACELIFT_DIR / "inference.py").exists():
        sys.exit(
            f"FaceLift code not found in {FACELIFT_DIR}.\n"
            "Run: git submodule update --init"
        )
    if str(FACELIFT_DIR) not in sys.path:
        sys.path.insert(0, str(FACELIFT_DIR))


def relative_to_repo(path: Path) -> str:
    """Show a path relative to the repository root (keeps logs free of personal folders)."""
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def now_iso() -> str:
    """Current time in UTC, ISO 8601 format, for logs."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, data: dict) -> None:
    """Write a dictionary as nicely indented UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")


def read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def git_commit(directory: Path) -> str:
    """Return the current git commit of a directory, or 'unknown'."""
    try:
        return subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
