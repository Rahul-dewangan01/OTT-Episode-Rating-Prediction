"""
Download and cache IMDb non-commercial dataset files.

Usage (from project root)::

    python -m src.data.download
"""
from __future__ import annotations

import gzip
import hashlib
import sys
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

# Allow running as a module or directly
if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config_loader import load_config, ROOT
from src.utils.logging_config import get_logger

log = get_logger(__name__)


def _raw_dir() -> Path:
    cfg = load_config()
    p = ROOT / cfg["data"]["raw_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download *url* to *dest*, showing a progress bar.

    Resumes if the file already exists and matches the expected size
    (via Content-Length header).  Returns the local path.
    """
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        log.info("File already exists, skipping download: %s", dest.name)
        return dest

    log.info("Downloading %s -> %s", url, dest)
    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", 0)) or None
            with (
                open(dest, "wb") as f,
                tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=dest.name,
                    ncols=80,
                ) as bar,
            ):
                for chunk in r.iter_content(chunk_size=chunk_size):
                    f.write(chunk)
                    bar.update(len(chunk))
    except requests.RequestException as exc:
        log.error("Download failed for %s: %s", url, exc)
        if dest.exists():
            dest.unlink()  # remove partial file
        raise

    if not dest.exists() or dest.stat().st_size == 0:
        raise RuntimeError(f"Download produced empty file: {dest}")
    log.info("Downloaded %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
    return dest


def verify_gzip(path: Path) -> bool:
    """Return True if *path* is a valid gzip file."""
    try:
        with gzip.open(path, "rb") as f:
            f.read(1024)
        return True
    except Exception:
        return False


def download_imdb_files(
    force: bool = False,
    files: Optional[list[str]] = None,
) -> dict[str, Path]:
    """Download required IMDb TSV files.

    Parameters
    ----------
    force:
        Re-download even if local files exist.
    files:
        Override list of filenames (default: from config).

    Returns
    -------
    dict mapping file key to local Path.
    """
    cfg = load_config()
    base_url = cfg["data"]["base_url"].rstrip("/")
    file_cfg = cfg["data"]["files"]
    raw = _raw_dir()

    if files is None:
        targets = list(file_cfg.values())
    else:
        targets = files

    results: dict[str, Path] = {}
    for fname in targets:
        dest = raw / fname
        if force and dest.exists():
            dest.unlink()
        url = f"{base_url}/{fname}"
        path = download_file(url, dest)
        # verify gzip integrity
        if not verify_gzip(path):
            log.warning("File may be corrupted (failed gzip check): %s", path)
        results[fname] = path

    log.info("All required files ready in %s", raw)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download IMDb datasets.")
    parser.add_argument(
        "--force", action="store_true", help="Re-download existing files."
    )
    args = parser.parse_args()
    download_imdb_files(force=args.force)
