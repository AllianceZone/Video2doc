"""Pipeline orchestration.

``run_pipeline(ctx)`` walks the stages in order, skips a stage when
``ctx.config.resume`` is set and its output already exists, emits a progress
event around each one, and returns a :class:`~v2d_core.types.Notes`.

Stages are small and mostly-pure -- each reads/writes files under
``ctx.project_dir`` and hands the growing ``Notes`` along. This mirrors the
historical ``video2doc/main.py:process_one_video`` flow, made resumable and
observable.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .audio import extract_audio_clip, extract_audio_track, is_audio_file
from .config import PipelineConfig
from .log import get_logger
from .sections import (
    compute_sections,
    group_sections_for_summary,
    representative_images,
)
from .source import resolve_source
from .summarize import get_summarizer, summarize_group
from .timecode import slugify
from .transcribe import (
    full_text,
    merge_into_sentences,
    parse_external_transcript,
    transcribe,
)
from .types import Group, Notes, Section, Segment
from .video import extract_frames, get_media_duration
from .vision import deduplicate_frames

logger = get_logger("pipeline")

EventFn = Callable[[str, str, dict], None]


@dataclass
class RunContext:
    """Everything a run needs: where it writes, what it's processing, how it's
    configured, and where progress events go."""

    project_dir: Path
    source_type: str = "local"
    source_ref: str = ""
    config: PipelineConfig = field(default_factory=PipelineConfig)
    title: str = ""
    video_quality: str = "1080p"
    on_event: Optional[EventFn] = None

    # legacy-compatible subdirectory names (so `resume` works against an
    # existing output/<name>/ tree produced by the old CLI)
    frames_raw_dirname: str = "frames_raw"
    frames_dirname: str = "frames_deduped"
    transcript_dirname: str = "transcript"
    audio_notes_dirname: str = "audio_notes"
    keep_raw_frames: bool = True

    def __post_init__(self) -> None:
        self.project_dir = Path(self.project_dir)

    # ---- directories -------------------------------------------------------
    @property
    def frames_raw_dir(self) -> Path:
        return self.project_dir / self.frames_raw_dirname

    @property
    def frames_dir(self) -> Path:
        return self.project_dir / self.frames_dirname

    @property
    def transcript_dir(self) -> Path:
        return self.project_dir / self.transcript_dirname

    @property
    def audio_notes_dir(self) -> Path:
        return self.project_dir / self.audio_notes_dirname

    # ---- events ----------------------------------------------------------
    def emit(self, stage: str, status: str, **extra) -> None:
        logger.info(f"[{stage}] {status}" + (f" {extra}" if extra else ""))
        if self.on_event:
            self.on_event(stage, status, extra)


def run_pipeline(ctx: RunContext) -> Notes:
    cfg = ctx.config
    resume = cfg.resume
    ctx.project_dir.mkdir(parents=True, exist_ok=True)

    # ---- resolve source -------------------------------------------------
    ctx.emit("resolve_source", "running")
    media_path = resolve_source(ctx.source_type, ctx.source_ref,
                                ctx.project_dir / "_download", ctx.video_quality)
    audio_only = is_audio_file(media_path)
    title = ctx.title or slugify(media_path.stem)
    ctx.emit("resolve_source", "done", media=str(media_path), audio_only=audio_only)

    notes = Notes(
        title=title,
        source={"kind": ctx.source_type, "ref": ctx.source_ref, "file": media_path.name},
        config=cfg.model_dump(),
        audio_only=audio_only,
    )
    try:
        notes.duration_s = get_media_duration(media_path)
    except Exception:
        notes.duration_s = 0.0

    # ---- frames -------------------------------------------------------
    kept_frames: list[Path] = []
    if not audio_only:
        fe = cfg.frame_extraction
        if resume and ctx.frames_raw_dir.is_dir() and any(ctx.frames_raw_dir.iterdir()):
            ctx.emit("extract_frames", "skipped")
            raw_frames = sorted(ctx.frames_raw_dir.glob(f"*.{fe.image_format}"))
        else:
            ctx.emit("extract_frames", "running")
            raw_frames = extract_frames(
                media_path, ctx.frames_raw_dir, mode=fe.mode,
                interval_seconds=fe.interval_seconds, scene_threshold=fe.scene_threshold,
                image_format=fe.image_format, jpg_quality=fe.jpg_quality,
            )
            ctx.emit("extract_frames", "done", count=len(raw_frames))

        dd = cfg.dedup
        if resume and ctx.frames_dir.is_dir() and any(ctx.frames_dir.iterdir()):
            ctx.emit("dedup", "skipped")
            kept_frames = sorted(ctx.frames_dir.glob(f"*.{fe.image_format}"))
        else:
            ctx.emit("dedup", "running")
            kept_frames = deduplicate_frames(
                raw_frames, ctx.frames_dir, enabled=dd.enabled,
                hamming_threshold=dd.hamming_threshold, blur_check=dd.blur_check,
                blur_threshold=dd.blur_threshold, blank_check=dd.blank_check,
                blank_std_threshold=dd.blank_std_threshold,
            )
            ctx.emit("dedup", "done", count=len(kept_frames))

        if not ctx.keep_raw_frames and ctx.frames_raw_dir.exists():
            import shutil

            shutil.rmtree(ctx.frames_raw_dir, ignore_errors=True)

    # ---- transcribe -------------------------------------------------
    tr = cfg.transcription
    raw_path = ctx.transcript_dir / "segments.raw.json"
    if resume and raw_path.exists():
        ctx.emit("transcribe", "skipped")
        raw_segments: list[Segment] = json.loads(raw_path.read_text(encoding="utf-8"))
    else:
        ctx.emit("transcribe", "running", engine=tr.engine)
        if tr.engine == "external":
            if not tr.external_transcript_path:
                raise ValueError("transcription.engine='external' but external_transcript_path is unset")
            raw_segments = parse_external_transcript(
                Path(tr.external_transcript_path), media_duration=notes.duration_s or None)
        else:
            audio_path = extract_audio_track(media_path, ctx.project_dir / "audio.wav")
            raw_segments = transcribe(
                audio_path, engine=tr.engine, local_model=tr.local_model,
                local_device=tr.local_device, local_compute_type=tr.local_compute_type,
                api_key_env=tr.api_key_env, api_model=tr.api_model, language=tr.language,
            )
        ctx.transcript_dir.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(json.dumps(raw_segments, indent=2, ensure_ascii=False), encoding="utf-8")
        ctx.emit("transcribe", "done", segments=len(raw_segments))

    merged = merge_into_sentences(raw_segments)
    notes.transcript = [Segment(s["start"], s["end"], s["text"]) for s in merged]

    from .render.transcript import write_transcript_files

    write_transcript_files(merged, ctx.transcript_dir, base_name="transcript")

    # ---- sections + group summaries -----------------------------------
    # Computed BEFORE the overall summary on purpose: when sections exist, the
    # overall summary is built from these group summaries rather than the raw
    # transcript (see below).
    sm = cfg.summarization
    sec_cfg = cfg.sectioning
    group_summary_texts: list[str] = []
    if not audio_only and sec_cfg.enabled and kept_frames:
        ctx.emit("sections", "running")
        raw_sections = compute_sections(
            kept_frames, merged, similarity_threshold=sec_cfg.similarity_threshold,
            max_chunk_seconds=sec_cfg.max_chunk_seconds,
            max_frames_per_chunk=sec_cfg.max_frames_per_chunk,
        )
        for i, rs in enumerate(raw_sections, 1):
            rep = representative_images(rs)
            transcript_text = " ".join(s["text"].strip() for s in rs["segments"]).strip()
            clip = None
            if sec_cfg.generate_audio_notes:
                clip = extract_audio_clip(media_path, rs["start"], rs["end"], ctx.audio_notes_dir)
            notes.sections.append(Section(
                id=f"s{i:03d}", start=rs["start"], end=rs["end"],
                frames=[p.name for p in rs["frames"]],
                representative=[p.name for p in rep],
                transcript_text=transcript_text,
                audio_clip=clip.name if clip else None,
            ))
            rs["_section_id"] = f"s{i:03d}"

        groups = group_sections_for_summary(
            raw_sections, group_size=sec_cfg.summary_group_size,
            max_group_seconds=sec_cfg.max_summary_group_seconds)

        group_summarizer = get_summarizer(
            sec_cfg.group_summary_method, api_key_env=sm.api_key_env, openai_model=sm.openai_model,
            ollama_model=sm.ollama_model, ollama_host=sm.ollama_host,
            anthropic_api_key_env=sm.anthropic_api_key_env, claude_model=sm.claude_model)
        for g in groups:
            gr = {"summary": "", "key_points": []}
            if sm.enabled:
                gr = summarize_group(
                    g, group_summarizer, style="action_items",
                    max_summary_sentences=sec_cfg.group_max_summary_sentences,
                    max_key_points=sec_cfg.group_max_key_points)
            notes.groups.append(Group(
                start=g["start"], end=g["end"],
                section_ids=[s["_section_id"] for s in g["sections"]],
                summary=gr["summary"], key_points=gr["key_points"],
            ))
            if gr["summary"] or gr["key_points"]:
                # Each key point on its own line (not one "Key points: A; B; C"
                # blob) so the local extractive summarizer's sentence splitter
                # treats every point as its own candidate sentence instead of
                # picking the whole annotated line verbatim.
                group_summary_texts.append("\n".join([gr["summary"], *gr["key_points"]]).strip())
        ctx.emit("sections", "done", sections=len(notes.sections), groups=len(notes.groups))

    # ---- overall summary -------------------------------------------------
    # Hierarchical when section-group summaries are available: summarize THOSE
    # (a few KB of already-condensed text) rather than the raw transcript, which
    # can run to tens of thousands of characters. Long-context summarization is
    # where small/local models most often drift into markdown formatting,
    # chattiness, or invented-sounding filler instead of a clean, faithful
    # paragraph -- condensed group summaries are both shorter and cleaner input.
    if sm.enabled:
        ctx.emit("summarize", "running")
        summarizer = get_summarizer(sm.method, api_key_env=sm.api_key_env, openai_model=sm.openai_model,
                                    ollama_model=sm.ollama_model, ollama_host=sm.ollama_host,
                                    anthropic_api_key_env=sm.anthropic_api_key_env,
                                    claude_model=sm.claude_model)
        source_text = "\n\n".join(group_summary_texts) if group_summary_texts else full_text(merged)
        overall = summarizer.summarize(
            source_text, style="narrative",
            max_summary_sentences=sm.max_summary_sentences, max_key_points=sm.max_key_points)
        notes.summary, notes.key_points = overall["summary"], overall["key_points"]
        ctx.emit("summarize", "done")

    notes.save(ctx.project_dir / "notes.json")
    ctx.emit("pipeline", "done")
    return notes


# ---------------------------------------------------------------------------
# Rendering (kept separate from run_pipeline so a front end can re-render an
# already-processed project -- edited summary, changed output formats -- from
# its saved Notes alone, without touching the source media again)
# ---------------------------------------------------------------------------

def notes_to_render_groups(notes: Notes, frames_dir: Path,
                           audio_notes_dir: Path) -> list[dict]:
    """Adapt a ``Notes`` into the ``groups`` shape the docx/pptx section
    renderers expect. (Phase 2 pushes ``Notes`` into the renderers directly and
    drops this.)"""
    groups: list[dict] = []
    for g in notes.groups:
        sections = []
        for s in notes.sections_in(g):
            sections.append({
                "start": s.start, "end": s.end,
                "images": [frames_dir / name for name in s.representative],
                "audio_clip": (audio_notes_dir / s.audio_clip) if s.audio_clip else None,
                "transcript_text": s.transcript_text,
            })
        groups.append({
            "start": g.start, "end": g.end,
            "summary": g.summary, "key_points": g.key_points, "sections": sections,
        })
    return groups


def render_documents(notes: Notes, ctx: RunContext, *, formats: "tuple[str, ...]" = ("docx", "pptx"),
                     docx_path: Optional[Path] = None, pptx_path: Optional[Path] = None,
                     ) -> dict[str, Path]:
    """Render the requested ``formats`` for ``notes``, picking the right layout:
    audio-only -> transcript report; sections present -> 4-part report;
    otherwise -> one entry per frame."""
    from .render import (
        build_audio_docx,
        build_audio_pptx,
        build_frames_docx,
        build_frames_pptx,
        build_sections_docx,
        build_sections_pptx,
    )

    base_name = slugify(notes.title) if notes.title else "video_report"
    docx_path = docx_path or ctx.project_dir / f"{base_name}.docx"
    pptx_path = pptx_path or ctx.project_dir / f"{base_name}.pptx"
    segments = [s.to_dict() for s in notes.transcript]
    iw = ctx.config.render.image_width_inches
    want_docx, want_pptx = "docx" in formats, "pptx" in formats
    out: dict[str, Path] = {}

    if notes.audio_only:
        if want_docx:
            build_audio_docx(segments, notes.title, docx_path, notes.summary, notes.key_points)
        if want_pptx:
            build_audio_pptx(segments, notes.title, pptx_path, notes.summary, notes.key_points)
    elif notes.groups:
        groups = notes_to_render_groups(notes, ctx.frames_dir, ctx.audio_notes_dir)
        if want_docx:
            build_sections_docx(groups, notes.title, docx_path, notes.summary, notes.key_points, iw)
        if want_pptx:
            build_sections_pptx(groups, notes.title, pptx_path, notes.summary, notes.key_points)
    else:
        frames = sorted(ctx.frames_dir.glob("frame_*"))
        if want_docx:
            build_frames_docx(frames, segments, notes.title, docx_path, iw, notes.summary, notes.key_points)
        if want_pptx:
            build_frames_pptx(frames, segments, notes.title, pptx_path, notes.summary, notes.key_points)

    if want_docx:
        out["docx"] = docx_path
    if want_pptx:
        out["pptx"] = pptx_path
    return out
