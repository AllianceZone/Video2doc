"""Plain transcript exports: ``.json`` (machine-readable), ``.txt`` (timestamped
lines), ``.srt`` (subtitles)."""

from __future__ import annotations

import json
from pathlib import Path

from ..log import get_logger
from ..timecode import seconds_to_hhmmss, to_srt_time

logger = get_logger("render.transcript")

Segment = dict


def write_transcript_files(segments: list[Segment], output_dir: Path,
                           base_name: str = "transcript") -> dict[str, Path]:
    """Write ``<base_name>.json/.txt/.srt`` into ``output_dir``. Returns the paths."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / f"{base_name}.json"
    json_path.write_text(json.dumps(segments, indent=2, ensure_ascii=False), encoding="utf-8")

    txt_path = output_dir / f"{base_name}.txt"
    txt_path.write_text(
        "\n".join(f"[{seconds_to_hhmmss(s['start'])}] {s['text']}" for s in segments),
        encoding="utf-8",
    )

    srt_path = output_dir / f"{base_name}.srt"
    srt_lines: list[str] = []
    for i, seg in enumerate(segments, start=1):
        srt_lines += [str(i), f"{to_srt_time(seg['start'])} --> {to_srt_time(seg['end'])}",
                      seg["text"], ""]
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    logger.info(f"Wrote transcript files: {json_path.name}, {txt_path.name}, {srt_path.name}")
    return {"json": json_path, "txt": txt_path, "srt": srt_path}
