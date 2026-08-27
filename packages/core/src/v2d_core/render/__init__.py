"""Renderers: turn the structured document into Word, PowerPoint, and plain
transcript files. Every renderer is a view -- the structured data is the source
of truth.
"""

from .docx import build_audio_docx, build_frames_docx, build_sections_docx
from .pptx import build_audio_pptx, build_frames_pptx, build_sections_pptx
from .transcript import write_transcript_files

__all__ = [
    "build_sections_docx",
    "build_frames_docx",
    "build_audio_docx",
    "build_sections_pptx",
    "build_frames_pptx",
    "build_audio_pptx",
    "write_transcript_files",
]
