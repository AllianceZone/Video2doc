"""Resolve a source reference (URL or path) to a local media file.

Ported from ``video2notes/pipeline/video.py``; heavy download libraries
(``yt_dlp``, ``gdown``) are imported lazily so importing this module stays cheap.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from .log import get_logger

logger = get_logger("source")


def resolve_source(source_type: str, source_ref: str, work_dir: Path,
                   video_quality: str = "1080p") -> Path:
    """Resolve ``(source_type, source_ref)`` to a local file path.

      - ``"upload"`` / ``"local"`` / ``"local_path"``: already a local path
      - ``"youtube"``: download via yt-dlp
      - ``"gdrive"``: download via gdown
      - ``"zoho"``: best-effort direct HTTP download
    """
    source_type = (source_type or "").lower().strip()
    if source_type in ("upload", "local", "local_path"):
        path = Path(source_ref).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Local file not found: {path}")
        return path
    if source_type == "youtube":
        return _download_youtube(source_ref, video_quality, work_dir)
    if source_type == "gdrive":
        return _download_gdrive(source_ref, work_dir)
    if source_type == "zoho":
        return _download_zoho(source_ref, work_dir)
    raise ValueError(f"Unknown source_type '{source_type}'")


def _download_youtube(url: str, video_quality: str, work_dir: Path) -> Path:
    import yt_dlp

    work_dir.mkdir(parents=True, exist_ok=True)
    height = "".join(ch for ch in video_quality if ch.isdigit()) or "1080"
    fmt = f"bestvideo[height<={height}]+bestaudio/best[height<={height}]/best"
    ydl_opts = {
        "format": fmt,
        "outtmpl": str(work_dir / "%(title)s.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": False,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filepath = Path(ydl.prepare_filename(info))
        if not filepath.exists():
            filepath = filepath.with_suffix(".mp4")
        if not filepath.exists():
            candidates = sorted(work_dir.glob("*"), key=lambda f: f.stat().st_mtime, reverse=True)
            if not candidates:
                raise FileNotFoundError("yt-dlp reported success but no output file was found.")
            filepath = candidates[0]
    return filepath


def _download_gdrive(url: str, work_dir: Path) -> Path:
    import gdown

    work_dir.mkdir(parents=True, exist_ok=True)
    output_path = gdown.download(url=url, output=str(work_dir) + "/", fuzzy=True, quiet=False)
    if not output_path:
        raise RuntimeError("gdown failed to download the file. Check sharing permissions.")
    return Path(output_path)


def _download_zoho(url: str, work_dir: Path) -> Path:
    import requests

    work_dir.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, allow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        filename = "zoho_download.mp4"
        cd = r.headers.get("content-disposition", "")
        if "filename=" in cd:
            filename = cd.split("filename=")[-1].strip('"; ')
        out_path = work_dir / filename
        with open(out_path, "wb") as f:
            shutil.copyfileobj(r.raw, f)
    return out_path
