"""Speech-to-text and transcript preparation.

  - ``transcribe_local``  : faster-whisper (CTranslate2, CPU/GPU, no PyTorch)
  - ``transcribe_api``     : OpenAI Whisper API
  - ``parse_external_transcript`` : bring-your-own .json/.srt/.vtt/.txt
  - ``transcribe``         : dispatcher over ``engine`` (local | api | external)
  - ``merge_into_sentences`` : fold choppy fragments into sentence-level segments
    *before* anything downstream uses them

Segment shape everywhere: ``{"start": float, "end": float, "text": str}``.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

from .log import get_logger

logger = get_logger("transcribe")

Segment = dict  # {"start": float, "end": float, "text": str}


# ---------------------------------------------------------------------------
# Transcription engines
# ---------------------------------------------------------------------------

def transcribe_local(audio_path: Path, model_name: str = "medium", device: str = "auto",
                     compute_type: str = "auto", language: Optional[str] = None) -> list[Segment]:
    from faster_whisper import WhisperModel

    logger.info(f"Loading local Whisper model '{model_name}' (device={device}) ...")
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    segments_iter, info = model.transcribe(str(audio_path), language=language or None, vad_filter=True)
    segments = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments_iter]
    logger.info(f"Local transcription: {len(segments)} segments (language: {info.language})")
    return segments


def transcribe_api(audio_path: Path, api_key: str, model: str = "whisper-1",
                   language: Optional[str] = None) -> list[Segment]:
    from openai import OpenAI

    if not api_key:
        raise EnvironmentError("OpenAI API key is required for API transcription.")
    client = OpenAI(api_key=api_key)
    with open(audio_path, "rb") as f:
        response = client.audio.transcriptions.create(
            model=model, file=f, language=language or None,
            response_format="verbose_json", timestamp_granularities=["segment"],
        )
    segments = []
    for seg in response.segments:
        start = seg["start"] if isinstance(seg, dict) else seg.start
        end = seg["end"] if isinstance(seg, dict) else seg.end
        text = seg["text"] if isinstance(seg, dict) else seg.text
        segments.append({"start": start, "end": end, "text": text.strip()})
    logger.info(f"API transcription: {len(segments)} segments")
    return segments


def transcribe(audio_path: Path, engine: str = "local", *, local_model: str = "medium",
               local_device: str = "auto", local_compute_type: str = "auto",
               api_key_env: str = "OPENAI_API_KEY", api_model: str = "whisper-1",
               language: str = "en") -> list[Segment]:
    """Dispatch to the configured engine. ``engine="external"`` is handled by the
    caller (it has no audio path) -- use :func:`parse_external_transcript`."""
    if engine == "local":
        return transcribe_local(audio_path, local_model, local_device, local_compute_type, language)
    if engine == "api":
        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            raise EnvironmentError(f"Environment variable '{api_key_env}' is not set.")
        return transcribe_api(audio_path, api_key=api_key, model=api_model, language=language)
    raise ValueError(f"Unknown transcription engine '{engine}'. Use 'local', 'api', or 'external'.")


# ---------------------------------------------------------------------------
# External transcript parsing (bring-your-own-transcript)
# ---------------------------------------------------------------------------

_TXT_LINE_RE = re.compile(r"^\[?(\d+):(\d+):(\d+)(?:[.,](\d+))?\]?\s*(.*)$")
_SRT_TIME_RE = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
_VTT_TIME_RE = re.compile(r"(\d+):(\d+):(\d+)[.,](\d+)\s*-->\s*(\d+):(\d+):(\d+)[.,](\d+)")


def _ts_to_seconds(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_external_transcript(path: Path, media_duration: Optional[float] = None) -> list[Segment]:
    """Supports .json, .srt, .vtt, and .txt (timestamped or plain paragraphs)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"External transcript file not found: {path}")
    ext = path.suffix.lower()
    if ext == ".json":
        segments = _parse_json(path)
    elif ext == ".srt":
        segments = _parse_srt(path)
    elif ext == ".vtt":
        segments = _parse_vtt(path)
    elif ext == ".txt":
        raw = path.read_text(encoding="utf-8", errors="replace")
        has_timestamps = any(_TXT_LINE_RE.match(line.strip()) for line in raw.splitlines() if line.strip())
        segments = _parse_txt(path) if has_timestamps else _parse_txt_no_timestamps(path, media_duration)
    else:
        raise ValueError(f"Unsupported transcript extension '{ext}'")
    if not segments:
        raise ValueError(f"No transcript segments could be parsed from {path}")
    logger.info(f"Loaded {len(segments)} segments from external transcript: {path.name}")
    return segments


def _parse_json(path: Path) -> list[Segment]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data["segments"] if isinstance(data, dict) and "segments" in data else data
    out = []
    for seg in raw:
        start = float(seg.get("start", seg.get("start_time", 0.0)))
        end = float(seg.get("end", seg.get("end_time", start)))
        text = str(seg.get("text", "")).strip()
        if text:
            out.append({"start": start, "end": end, "text": text})
    return out


def _parse_srt(path: Path) -> list[Segment]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    out = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = [line for line in block.splitlines() if line.strip()]
        idx = next((i for i, line in enumerate(lines) if _SRT_TIME_RE.search(line)), None)
        if idx is None:
            continue
        m = _SRT_TIME_RE.search(lines[idx])
        start, end = _ts_to_seconds(*m.groups()[0:4]), _ts_to_seconds(*m.groups()[4:8])
        text = " ".join(lines[idx + 1:]).strip()
        if text:
            out.append({"start": start, "end": end, "text": text})
    return out


def _parse_vtt(path: Path) -> list[Segment]:
    raw = path.read_text(encoding="utf-8", errors="replace").replace("WEBVTT", "", 1)
    out = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = [line for line in block.splitlines() if line.strip()]
        idx = next((i for i, line in enumerate(lines) if _VTT_TIME_RE.search(line)), None)
        if idx is None:
            continue
        m = _VTT_TIME_RE.search(lines[idx])
        start, end = _ts_to_seconds(*m.groups()[0:4]), _ts_to_seconds(*m.groups()[4:8])
        text = re.sub(r"<[^>]+>", "", " ".join(lines[idx + 1:]).strip())
        if text:
            out.append({"start": start, "end": end, "text": text})
    return out


def _parse_txt(path: Path) -> list[Segment]:
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        m = _TXT_LINE_RE.match(line)
        if m:
            h, mm, s, ms, text = m.groups()
            start = int(h) * 3600 + int(mm) * 60 + int(s) + (int(ms) / 1000.0 if ms else 0.0)
            if text.strip():
                out.append({"start": start, "end": start, "text": text.strip()})
        elif out:
            out[-1]["text"] += " " + line
    for i in range(len(out) - 1):
        out[i]["end"] = out[i + 1]["start"]
    if out:
        out[-1]["end"] = out[-1]["start"] + 5.0
    return out


def _parse_txt_no_timestamps(path: Path, media_duration: Optional[float]) -> list[Segment]:
    """Plain paragraph transcript -- paragraphs spread proportionally (by length)
    across the media's actual duration."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", raw) if p.strip()]
    if not paragraphs:
        return []
    out = []
    if media_duration and media_duration > 0:
        lengths = [max(len(p), 1) for p in paragraphs]
        total = sum(lengths)
        cursor = 0.0
        for p, length in zip(paragraphs, lengths):
            span = media_duration * (length / total)
            out.append({"start": cursor, "end": cursor + span, "text": p})
            cursor += span
    else:
        cursor = 0.0
        for p in paragraphs:
            out.append({"start": cursor, "end": cursor + 8.0, "text": p})
            cursor += 8.0
    return out


# ---------------------------------------------------------------------------
# Sentence merging (after transcription/parsing, before anything downstream)
# ---------------------------------------------------------------------------

_SENTENCE_END_RE = re.compile(r'[.!?]["\')\]]?\s*$')


def merge_into_sentences(segments: list[Segment]) -> list[Segment]:
    """Group consecutive segments into sentence-level segments. A group ends
    when its accumulated text ends in ``.``/``!``/``?`` (optionally followed by a
    closing quote/bracket), or when the segments run out."""
    if not segments:
        return []
    merged: list[Segment] = []
    buf_text: list[str] = []
    buf_start = buf_end = None
    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue
        if buf_start is None:
            buf_start = seg["start"]
        buf_end = seg["end"]
        buf_text.append(text)
        if _SENTENCE_END_RE.search(text):
            merged.append({"start": buf_start, "end": buf_end, "text": " ".join(buf_text).strip()})
            buf_text, buf_start, buf_end = [], None, None
    if buf_text:
        merged.append({"start": buf_start, "end": buf_end, "text": " ".join(buf_text).strip()})
    return merged


def full_text(segments: list[Segment]) -> str:
    return " ".join(seg["text"].strip() for seg in segments if seg["text"].strip())


def split_sentences(text: str) -> list[str]:
    """Lightweight regex sentence splitter (no NLTK / corpus download)."""
    text = text.strip()
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'])', text)
    return [p.strip() for p in parts if p.strip()]
