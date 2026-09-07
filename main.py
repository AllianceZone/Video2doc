#!/usr/bin/env python3
"""
video2doc CLI: turn a video or audio recording into a Word document + PowerPoint
deck of deduplicated frames, a timestamped transcript, semantic sections, an AI
summary, and key points.

Usage:
    python main.py [--config config/config.yaml]

Edit config/config.yaml to point at your source and tune every stage. The
pipeline itself lives in the `v2d_core` package (packages/core); this file only
reads config, resolves the source, and drives it.
"""

import argparse
from pathlib import Path

import yaml

from v2d_core.audio import AUDIO_EXTENSIONS
from v2d_core.config import PipelineConfig
from v2d_core.log import configure_logging, get_logger
from v2d_core.pipeline import RunContext, render_documents, run_pipeline
from v2d_core.source import resolve_source
from v2d_core.timecode import slugify

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
MEDIA_EXTENSIONS = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS

logger = get_logger("cli")


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def process_one_media(media_path: Path, cfg: dict, base_out: Path) -> dict:
    """Run the full pipeline for a single already-resolved video or audio file."""
    out_cfg = cfg.get("output", {})
    title = slugify(media_path.stem)
    project_dir = base_out / title

    ctx = RunContext(
        project_dir=project_dir,
        source_type="local",
        source_ref=str(media_path),
        config=PipelineConfig.from_legacy_yaml(cfg),
        title=title,
        keep_raw_frames=out_cfg.get("keep_raw_frames", True),
    )
    logger.info(f"Project output directory: {project_dir}")
    notes = run_pipeline(ctx)

    formats = tuple(
        fmt for fmt, enabled in (
            ("docx", out_cfg.get("generate_docx", True)),
            ("pptx", out_cfg.get("generate_pptx", True)),
        ) if enabled
    )
    rendered: dict = {}
    if formats:
        # Filenames default to the project's own title (render_documents' own
        # default) unless config.yaml pins an explicit docx_filename/pptx_filename.
        docx_filename = out_cfg.get("docx_filename")
        pptx_filename = out_cfg.get("pptx_filename")
        rendered = render_documents(
            notes, ctx, formats=formats,
            docx_path=project_dir / docx_filename if docx_filename else None,
            pptx_path=project_dir / pptx_filename if pptx_filename else None,
        )

    logger.info("=" * 60)
    logger.info(f"DONE: {title}")
    logger.info(f"  Structured notes: {project_dir / 'notes.json'}")
    logger.info(f"  Transcript:       {ctx.transcript_dir}")
    if not notes.audio_only:
        logger.info(f"  Frames (deduped): {ctx.frames_dir}  ({len(notes.sections) or '-'} sections)")
    for fmt, path in rendered.items():
        logger.info(f"  {fmt.upper():14s}    {path}")
    logger.info("=" * 60)
    return {"project_dir": project_dir, "notes": notes, **rendered}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Video/audio -> frames + transcript + summary -> Word/PowerPoint")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    configure_logging(cfg.get("logging", {}).get("level", "INFO"))

    in_cfg = cfg["input"]
    base_out = Path(cfg["output"]["base_dir"])
    base_out.mkdir(parents=True, exist_ok=True)
    downloads_dir = base_out / "_downloads"

    if in_cfg["source_type"] == "local_folder":
        folder = Path(in_cfg["source"]).expanduser().resolve()
        media = sorted(p for p in folder.iterdir() if p.suffix.lower() in MEDIA_EXTENSIONS)
        if not media:
            logger.error(f"No video/audio files found in {folder}")
            return
        logger.info(f"Batch mode: found {len(media)} file(s) in {folder}")
        for i, media_path in enumerate(media, 1):
            logger.info(f"--- [{i}/{len(media)}] {media_path.name} ---")
            try:
                process_one_media(media_path, cfg, base_out)
            except Exception as e:
                logger.error(f"Failed on {media_path.name}: {e}")
        return

    media_path = resolve_source(
        in_cfg["source_type"], in_cfg["source"], downloads_dir,
        video_quality=in_cfg.get("video_quality", "1080p"),
    )
    process_one_media(media_path, cfg, base_out)


if __name__ == "__main__":
    main()
