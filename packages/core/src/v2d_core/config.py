"""One config model for the whole pipeline.

Every tunable lives here and is threaded into stage functions as explicit
arguments -- no stage reads ``os.environ`` or a global. Front ends build a
``PipelineConfig`` (from a YAML file, request JSON, or UI widgets) and hand it
to :func:`v2d_core.pipeline.run_pipeline`.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class FrameExtractionConfig(BaseModel):
    mode: str = "hybrid"  # fixed | scene | hybrid
    interval_seconds: float = 5.0
    scene_threshold: float = 27.0
    image_format: str = "jpg"  # jpg | png
    jpg_quality: int = 95


class DedupConfig(BaseModel):
    enabled: bool = True
    hamming_threshold: int = 5
    blur_check: bool = True
    blur_threshold: float = 60.0
    blank_check: bool = True
    blank_std_threshold: float = 8.0


class TranscriptionConfig(BaseModel):
    engine: str = "local"  # local | api | external
    local_model: str = "medium"
    local_device: str = "auto"
    local_compute_type: str = "auto"
    api_key_env: str = "OPENAI_API_KEY"
    api_model: str = "whisper-1"
    language: str = "en"
    # only used when engine == "external"
    external_transcript_path: Optional[str] = None


class SummarizationConfig(BaseModel):
    enabled: bool = True
    method: str = "auto"  # auto | local | openai | ollama | claude
    max_summary_sentences: int = 5
    max_key_points: int = 8
    openai_model: str = "gpt-4o-mini"
    api_key_env: str = "OPENAI_API_KEY"
    # "ollama" = a local LLM served by Ollama (https://ollama.com) -- no API key,
    # no internet, but Ollama must be installed, running, and the model pulled.
    ollama_model: str = "qwen2.5:3b"
    ollama_host: str = "http://localhost:11434"
    # "claude" = Anthropic's Claude API. "auto" also picks Claude whenever the
    # anthropic_api_key_env variable is set (ahead of OpenAI).
    claude_model: str = "claude-opus-5-5"
    anthropic_api_key_env: str = "ANTHROPIC_API_KEY"


class SectioningConfig(BaseModel):
    """Grouping deduped frames into topically-coherent sections, and grouping
    those sections again so summaries have enough material to compress."""

    enabled: bool = True
    similarity_threshold: float = 0.15
    max_chunk_seconds: float = 60.0
    max_frames_per_chunk: int = 4
    generate_audio_notes: bool = True
    summary_group_size: int = 6
    max_summary_group_seconds: float = 180.0
    group_summary_method: str = "local"  # auto | local | openai | ollama | claude
    group_max_summary_sentences: int = 3
    group_max_key_points: int = 6


class RenderConfig(BaseModel):
    image_width_inches: float = 6.0


class PipelineConfig(BaseModel):
    frame_extraction: FrameExtractionConfig = Field(default_factory=FrameExtractionConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    transcription: TranscriptionConfig = Field(default_factory=TranscriptionConfig)
    summarization: SummarizationConfig = Field(default_factory=SummarizationConfig)
    sectioning: SectioningConfig = Field(default_factory=SectioningConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    # skip stages whose output already exists in the project directory
    resume: bool = True

    @classmethod
    def from_legacy_yaml(cls, cfg: dict[str, Any]) -> "PipelineConfig":
        """Build from the historical ``config/config.yaml`` shape used by the
        root ``video2doc`` CLI -- notably ``chunking`` -> ``sectioning`` and the
        ``external_transcript_dir`` / ``_filename`` pair -> a single path."""
        cfg = dict(cfg or {})
        tr = dict(cfg.get("transcription", {}))
        ext_path = None
        if tr.get("engine") == "external":
            d = tr.get("external_transcript_dir", "input_transcripts")
            f = tr.get("external_transcript_filename", "")
            ext_path = f"{d}/{f}" if f else None
        chunking = dict(cfg.get("chunking", {}))
        summ = dict(cfg.get("summarization", {}))
        out = dict(cfg.get("output", {}))
        return cls(
            frame_extraction=FrameExtractionConfig(**cfg.get("frame_extraction", {})),
            dedup=DedupConfig(**cfg.get("dedup", {})),
            transcription=TranscriptionConfig(
                engine=tr.get("engine", "local"),
                local_model=tr.get("local_model", "medium"),
                local_device=tr.get("local_device", "auto"),
                local_compute_type=tr.get("local_compute_type", "auto"),
                api_key_env=tr.get("api_key_env", "OPENAI_API_KEY"),
                api_model=tr.get("api_model", "whisper-1"),
                language=tr.get("language", "en"),
                external_transcript_path=ext_path,
            ),
            summarization=SummarizationConfig(
                enabled=summ.get("enabled", True),
                method=summ.get("method", "auto"),
                max_summary_sentences=summ.get("max_summary_sentences", 5),
                max_key_points=summ.get("max_key_points", 8),
                openai_model=summ.get("openai_model", "gpt-4o-mini"),
                api_key_env=summ.get("api_key_env", "OPENAI_API_KEY"),
                ollama_model=summ.get("ollama_model", "qwen2.5:3b"),
                ollama_host=summ.get("ollama_host", "http://localhost:11434"),
                claude_model=summ.get("claude_model", "claude-opus-5-5"),
                anthropic_api_key_env=summ.get("anthropic_api_key_env", "ANTHROPIC_API_KEY"),
            ),
            sectioning=SectioningConfig(
                enabled=chunking.get("enabled", True),
                similarity_threshold=chunking.get("similarity_threshold", 0.15),
                max_chunk_seconds=chunking.get("max_chunk_seconds", 60.0),
                max_frames_per_chunk=chunking.get("max_frames_per_chunk", 4),
                generate_audio_notes=chunking.get("generate_audio_notes", True),
                summary_group_size=chunking.get("summary_group_size", 6),
                max_summary_group_seconds=chunking.get("max_summary_group_seconds", 180.0),
                group_summary_method=chunking.get("group_summary_method", "local"),
                group_max_summary_sentences=chunking.get("group_max_summary_sentences", 3),
                group_max_key_points=chunking.get("group_max_key_points", 6),
            ),
            render=RenderConfig(image_width_inches=out.get("image_width_inches", 6.0)),
            resume=cfg.get("pipeline", {}).get("resume", True),
        )
