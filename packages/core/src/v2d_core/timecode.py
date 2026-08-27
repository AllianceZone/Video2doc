"""Timestamp <-> string helpers, shared by every stage.

Frame files are named ``frame_HH-MM-SS.jpg`` and audio-note clips
``clip_HH-MM-SS.mp3``; this stamp is the join key between frames and transcript
segments throughout the pipeline. Do not change the format without updating
every place that parses it.
"""

import re
from pathlib import Path


def seconds_to_hhmmss(seconds: float) -> str:
    """452.3 -> ``'00:07:32'``"""
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def seconds_to_stamp(seconds: float) -> str:
    """452.3 -> ``'00-07-32'`` (filename-safe)"""
    return seconds_to_hhmmss(seconds).replace(":", "-")


def hhmmss_to_seconds(stamp: str) -> float:
    """``'00-07-32'`` or ``'00:07:32'`` -> 452.0"""
    parts = [int(p) for p in re.split(r"[:\-]", stamp)]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts[-3:]
    return h * 3600 + m * 60 + s


def frame_start_seconds(frame_path: Path | str) -> float:
    """Timestamp encoded in a ``frame_HH-MM-SS.<ext>`` filename."""
    stem = Path(frame_path).stem
    return hhmmss_to_seconds(stem.replace("frame_", ""))


def to_srt_time(seconds: float) -> str:
    ms = int(round((seconds - int(seconds)) * 1000))
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def slugify(name: str) -> str:
    """Make a string safe to use as a folder / file name."""
    name = re.sub(r"[^\w\-. ]", "_", name)
    return name.strip().replace(" ", "_")[:120] or "video"
