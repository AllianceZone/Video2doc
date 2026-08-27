"""Probe media duration and extract candidate frames (before dedup).

Frames are written as ``frame_HH-MM-SS.<ext>`` -- the timestamp in the name is
the join key with transcript segments downstream.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .ffmpeg import ffmpeg_bin, ffprobe_bin
from .log import get_logger
from .timecode import seconds_to_stamp

logger = get_logger("video")


def get_media_duration(path: Path) -> float:
    """Seconds. Uses ffprobe; falls back to parsing ``ffmpeg -i`` output when
    ffprobe isn't available."""
    try:
        cmd = [ffprobe_bin(), "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", str(path)]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except (RuntimeError, ValueError, subprocess.CalledProcessError):
        proc = subprocess.run([ffmpeg_bin(), "-i", str(path)], capture_output=True, text=True)
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", proc.stderr)
        if not m:
            raise RuntimeError(f"Could not determine duration of {path}")
        h, mm, ss = m.groups()
        return int(h) * 3600 + int(mm) * 60 + float(ss)


def _scene_change_timestamps(video_path: Path, threshold: float) -> list[float]:
    from scenedetect import ContentDetector, detect

    scene_list = detect(str(video_path), ContentDetector(threshold=threshold))
    return [scene[0].get_seconds() for scene in scene_list]


def _fixed_interval_timestamps(duration: float, interval_seconds: float) -> list[float]:
    ts: list[float] = []
    t = 0.0
    safe_duration = max(0.0, duration - 0.2)
    while t < safe_duration:
        ts.append(t)
        t += interval_seconds
    return ts


def _merge_timestamps(*lists: list[float], min_gap: float = 1.0) -> list[float]:
    all_ts = sorted(t for lst in lists for t in lst)
    merged: list[float] = []
    for t in all_ts:
        if not merged or (t - merged[-1]) >= min_gap:
            merged.append(t)
    return merged


def extract_frame_at(video_path: Path, timestamp: float, out_path: Path,
                     image_format: str = "jpg", jpg_quality: int = 95) -> bool:
    ff = ffmpeg_bin()

    def _cmd(ts: float) -> list[str]:
        c = [ff, "-y", "-ss", str(ts), "-i", str(video_path), "-frames:v", "1"]
        if image_format == "jpg":
            qscale = max(2, round((100 - jpg_quality) / 3) + 2)
            c += ["-q:v", str(qscale)]
        return c + [str(out_path)]

    result = subprocess.run(_cmd(timestamp), capture_output=True, text=True)
    if result.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        retry_ts = max(0.0, timestamp - 0.3)
        if retry_ts != timestamp:
            r2 = subprocess.run(_cmd(retry_ts), capture_output=True, text=True)
            if r2.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
                return True
        logger.warning(f"Failed to extract frame at {timestamp:.2f}s: {result.stderr[-300:]}")
        return False
    return True


def extract_frames(video_path: Path, output_dir: Path, mode: str = "hybrid",
                   interval_seconds: float = 5, scene_threshold: float = 27.0,
                   image_format: str = "jpg", jpg_quality: int = 95) -> list[Path]:
    """Extract candidate frames into ``output_dir``. Returns sorted paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    duration = get_media_duration(video_path)
    logger.info(f"Video duration: {duration:.1f}s")

    if mode == "fixed":
        timestamps = _fixed_interval_timestamps(duration, interval_seconds)
    elif mode == "scene":
        timestamps = _scene_change_timestamps(video_path, scene_threshold)
    elif mode == "hybrid":
        timestamps = _merge_timestamps(
            _fixed_interval_timestamps(duration, interval_seconds),
            _scene_change_timestamps(video_path, scene_threshold),
            min_gap=1.0,
        )
    else:
        raise ValueError(f"Unknown frame extraction mode '{mode}'")

    if not timestamps or timestamps[0] > 0.5:
        timestamps = [0.0] + timestamps

    saved: list[Path] = []
    for t in timestamps:
        out_path = output_dir / f"frame_{seconds_to_stamp(t)}.{image_format}"
        if extract_frame_at(video_path, t, out_path, image_format, jpg_quality):
            saved.append(out_path)

    saved.sort()
    logger.info(f"Extracted {len(saved)} frames (mode={mode}) from {video_path.name}")
    return saved
