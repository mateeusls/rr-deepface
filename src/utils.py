"""Utilities: list images, create output dir, safe copy with lock."""

import os
import shutil
import threading
from pathlib import Path

# Supported image extensions for runner and face photos
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_image_paths(directory: str | Path) -> list[Path]:
    """List all image file paths in directory (recursive=False, sorted by name)."""
    path = Path(directory)
    if not path.is_dir():
        return []
    return sorted(
        p for p in path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def ensure_output_dir(output_dir: str | Path) -> Path:
    """Create output directory if it does not exist. Returns Path."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out


# Lock used when copying files to output (thread-safe)
_copy_lock = threading.Lock()


def copy_to_output(
    source_path: str | Path,
    output_dir: str | Path,
) -> Path:
    """
    Copy source file to output_dir with a unique name (adds suffix if collision).
    Thread-safe. Returns path of the copied file.
    """
    with _copy_lock:
        src = Path(source_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        base = src.stem
        ext = src.suffix or ".jpg"
        dest = out_dir / f"{base}{ext}"
        counter = 0
        while dest.exists():
            counter += 1
            dest = out_dir / f"{base}_{counter}{ext}"
        shutil.copy2(src, dest)
        return dest
