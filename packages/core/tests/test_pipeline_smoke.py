"""End-to-end smoke test for v2d-core.

Runs the whole pipeline for real -- ffmpeg frame extraction, dedup, sectioning,
audio-note clipping, local extractive summarization, docx + pptx building --
with only the Whisper model call patched out (``transcribe_local`` returns fixed
segments so no model download is needed).

This is the fast primary regression guard for the pipeline;
``video2notes/tests/test_pipeline_smoke.py`` covers the same path through the
API + workers + DB + storage.
"""

from unittest.mock import patch

import pytest

from v2d_core.config import PipelineConfig
from v2d_core.pipeline import RunContext, render_documents, run_pipeline
from v2d_core.types import Notes

from .conftest import FAKE_SEGMENTS


def _config(**overrides) -> PipelineConfig:
    cfg = PipelineConfig()
    cfg.frame_extraction.mode = "fixed"
    cfg.frame_extraction.interval_seconds = 2
    cfg.transcription.engine = "local"
    cfg.summarization.method = "local"
    cfg.sectioning.group_summary_method = "local"
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_video_pipeline(test_video, tmp_path):
    ctx = RunContext(
        project_dir=tmp_path / "proj",
        source_type="local",
        source_ref=str(test_video),
        config=_config(),
        title="Smoke Test",
    )

    with patch("v2d_core.transcribe.transcribe_local", return_value=FAKE_SEGMENTS):
        notes = run_pipeline(ctx)

    assert isinstance(notes, Notes)
    assert notes.duration_s > 10
    assert notes.transcript, "expected merged transcript segments"
    assert notes.sections, "expected at least one section"
    assert notes.groups, "expected at least one summary group"
    for section in notes.sections:
        assert section.representative, "each section needs a representative frame"
        assert section.audio_clip, "audio notes were requested"
        assert (ctx.audio_notes_dir / section.audio_clip).exists()

    # notes.json round-trips
    reloaded = Notes.load(ctx.project_dir / "notes.json")
    assert reloaded.title == "Smoke Test"
    assert len(reloaded.sections) == len(notes.sections)

    # transcript exports
    assert (ctx.transcript_dir / "transcript.srt").read_text().find("-->") != -1

    out = render_documents(notes, ctx)
    assert out["docx"].stat().st_size > 1000
    assert out["pptx"].stat().st_size > 1000
    # filenames default to the project's own title, not a generic "video_report"
    assert out["docx"].name == "Smoke_Test.docx"
    assert out["pptx"].name == "Smoke_Test.pptx"


def test_render_documents_explicit_path_overrides_title_default(test_video, tmp_path):
    ctx = RunContext(project_dir=tmp_path / "proj", source_type="local",
                     source_ref=str(test_video), config=_config(), title="Some Title")
    with patch("v2d_core.transcribe.transcribe_local", return_value=FAKE_SEGMENTS):
        notes = run_pipeline(ctx)

    custom = ctx.project_dir / "custom_name.docx"
    out = render_documents(notes, ctx, formats=("docx",), docx_path=custom)
    assert out["docx"] == custom
    assert custom.exists()


def test_video_pipeline_resume(test_video, tmp_path):
    ctx = RunContext(project_dir=tmp_path / "proj", source_type="local",
                     source_ref=str(test_video), config=_config(), title="Resume Test")
    with patch("v2d_core.transcribe.transcribe_local", return_value=FAKE_SEGMENTS) as m:
        run_pipeline(ctx)
        assert m.call_count == 1
        # second run: frames + transcript already on disk -> whisper not called again
        run_pipeline(ctx)
        assert m.call_count == 1


def test_audio_only_pipeline(test_audio, tmp_path):
    ctx = RunContext(project_dir=tmp_path / "proj", source_type="local",
                     source_ref=str(test_audio), config=_config(), title="Audio Only")
    with patch("v2d_core.transcribe.transcribe_local", return_value=FAKE_SEGMENTS):
        notes = run_pipeline(ctx)

    assert notes.audio_only is True
    assert not notes.sections
    assert notes.transcript
    out = render_documents(notes, ctx)
    assert out["docx"].stat().st_size > 1000
    assert out["pptx"].stat().st_size > 1000


def test_overall_summary_uses_group_summaries_not_raw_transcript(test_video, tmp_path):
    """When sections/groups exist, the overall summary should be built from the
    already-condensed group summaries, not the full raw transcript -- long raw
    transcripts are exactly where small/local models drift into markdown
    formatting, chattiness, or invented-sounding filler (see summarize.py)."""
    ctx = RunContext(project_dir=tmp_path / "proj", source_type="local",
                     source_ref=str(test_video), config=_config(), title="Hierarchical Test")

    from v2d_core.summarize import LocalTextRankSummarizer
    from v2d_core.transcribe import full_text as full_text_fn

    original = LocalTextRankSummarizer.summarize
    calls: list = []

    def recording_summarize(self, text, *args, **kwargs):
        calls.append(text)
        return original(self, text, *args, **kwargs)

    with patch("v2d_core.transcribe.transcribe_local", return_value=FAKE_SEGMENTS), \
         patch.object(LocalTextRankSummarizer, "summarize", recording_summarize):
        notes = run_pipeline(ctx)

    assert notes.groups, "expected at least one summary group"
    # one call per group's takeaway summary, plus one final call for the overall summary
    assert len(calls) == len(notes.groups) + 1
    raw_transcript_text = full_text_fn([s.to_dict() for s in notes.transcript])
    overall_call_text = calls[-1]
    assert overall_call_text != raw_transcript_text, \
        "overall summary should be built from group summaries, not the raw transcript"
    assert any(g.summary and g.summary in overall_call_text for g in notes.groups), \
        "overall summary input should be built from the group summaries"


def test_sections_have_no_false_silence(test_video, tmp_path):
    """The 'no speech detected' regression: with speech spanning every section,
    no section should come out with empty transcript text."""
    ctx = RunContext(project_dir=tmp_path / "proj", source_type="local",
                     source_ref=str(test_video), config=_config(), title="Silence Test")
    long_segments = [
        {"start": 0.0, "end": 9.0, "text": "One long spoken sentence that runs across many rapidly changing frames without stopping."},
        {"start": 9.0, "end": 12.0, "text": "A short closing remark."},
    ]
    with patch("v2d_core.transcribe.transcribe_local", return_value=long_segments):
        notes = run_pipeline(ctx)

    assert notes.sections
    assert all(s.transcript_text.strip() for s in notes.sections), \
        "a section spanned by speech should never have empty transcript text"
