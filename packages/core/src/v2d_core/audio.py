"""Extract the audio track (for transcription) and cut short per-section clips.

The canonical model stores one audio track per project; per-section clips are
cut on demand for PowerPoint export, which genuinely needs embedded media.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

from .ffmpeg import ffmpeg_bin
from .log import get_logger
from .timecode import seconds_to_stamp

logger = get_logger("audio")

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".opus"}


def is_audio_file(path: Path | str) -> bool:
    return Path(path).suffix.lower() in AUDIO_EXTENSIONS


def extract_audio_track(source_path: Path, output_path: Path) -> Path:
    """16kHz mono WAV -- the format Whisper wants. Works on audio-only sources
    too (ffmpeg ignores ``-vn`` when there's no video stream)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin(), "-y", "-i", str(source_path), "-vn", "-acodec", "pcm_s16le",
           "-ar", "16000", "-ac", "1", str(output_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed: {result.stderr[-500:]}")
    return output_path


def extract_audio_clip(source_path: Path, start: float, end: float, output_dir: Path,
                       fmt: str = "mp3") -> Optional[Path]:
    """Cut ``[start, end)`` seconds into a standalone clip. ffmpeg clips silently
    to the available duration if ``end`` runs past the end of the source."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"clip_{seconds_to_stamp(start)}.{fmt}"
    duration = max(0.1, end - start)
    codec = "libmp3lame" if fmt == "mp3" else "pcm_s16le"
    cmd = [ffmpeg_bin(), "-y", "-ss", str(start), "-i", str(source_path), "-t", str(duration),
           "-vn", "-acodec", codec, "-q:a", "4", str(out_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        logger.warning(f"Failed to extract audio clip [{start:.1f}-{end:.1f}]s: {result.stderr[-300:]}")
        return None
    return out_path
