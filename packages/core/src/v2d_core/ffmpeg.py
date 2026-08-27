"""Locate ``ffmpeg`` / ``ffprobe``.

Prefer the system binaries; if they're not on ``PATH`` and the optional
``imageio-ffmpeg`` dependency is installed, fall back to the static binary it
ships (``pip install v2d-core[bundled-ffmpeg]``). This is the one place that
decides which binary the pipeline runs.
"""

from __future__ import annotations

import shutil
from functools import lru_cache

from .log import get_logger

logger = get_logger("ffmpeg")


@lru_cache(maxsize=None)
def ffmpeg_bin() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        path = imageio_ffmpeg.get_ffmpeg_exe()
        logger.info("system ffmpeg not found; using bundled imageio-ffmpeg binary")
        return path
    except Exception:
        raise RuntimeError(
            "ffmpeg not found on PATH. Install ffmpeg, or "
            "`pip install v2d-core[bundled-ffmpeg]` for a bundled fallback."
        )


@lru_cache(maxsize=None)
def ffprobe_bin() -> str:
    found = shutil.which("ffprobe")
    if found:
        return found
    # imageio-ffmpeg ships ffmpeg only; ffprobe features are reachable via
    # ffmpeg itself for our needs, but callers that specifically need ffprobe
    # should surface a clear error.
    raise RuntimeError(
        "ffprobe not found on PATH. Install the full ffmpeg suite "
        "(ffmpeg + ffprobe)."
    )
