"""The interchange model: ``Notes`` is the structured document the pipeline
builds and every renderer consumes. Serialised, it is the canonical
``notes.json`` for a project -- everything else (Word, PowerPoint, a web view)
is a rendering of it.

Kept deliberately plain (dataclasses + dict round-trip) so it has no runtime
dependencies and is trivial to diff, cache, and version.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

SCHEMA = "v2d/notes@1"


@dataclass
class Segment:
    """One sentence-level transcript segment (post sentence-merge)."""

    start: float
    end: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start, "end": self.end, "text": self.text}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Segment":
        return cls(start=float(d["start"]), end=float(d["end"]), text=str(d.get("text", "")))


@dataclass
class Section:
    """A topically-coherent slice of the recording: some frames, the speech in
    its window, an optional audio clip, and a mini-summary."""

    id: str
    start: float
    end: float
    frames: list[str] = field(default_factory=list)  # frame filenames, relative to assets dir
    representative: list[str] = field(default_factory=list)  # subset of `frames` actually shown
    transcript_text: str = ""
    summary: str = ""
    key_points: list[str] = field(default_factory=list)
    audio_clip: Optional[str] = None  # relative path, if a clip was cut

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start": self.start,
            "end": self.end,
            "frames": list(self.frames),
            "representative": list(self.representative),
            "transcript_text": self.transcript_text,
            "summary": self.summary,
            "key_points": list(self.key_points),
            "audio_clip": self.audio_clip,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Section":
        return cls(
            id=str(d["id"]),
            start=float(d["start"]),
            end=float(d["end"]),
            frames=list(d.get("frames", [])),
            representative=list(d.get("representative", [])),
            transcript_text=str(d.get("transcript_text", "")),
            summary=str(d.get("summary", "")),
            key_points=list(d.get("key_points", [])),
            audio_clip=d.get("audio_clip"),
        )


@dataclass
class Group:
    """Several consecutive sections combined for one real summary. Grouping only
    affects where the *summary* is generated -- the section-level display is
    untouched."""

    start: float
    end: float
    section_ids: list[str] = field(default_factory=list)
    summary: str = ""
    key_points: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "section_ids": list(self.section_ids),
            "summary": self.summary,
            "key_points": list(self.key_points),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Group":
        return cls(
            start=float(d["start"]),
            end=float(d["end"]),
            section_ids=list(d.get("section_ids", [])),
            summary=str(d.get("summary", "")),
            key_points=list(d.get("key_points", [])),
        )


@dataclass
class Notes:
    """The whole structured document for one project."""

    title: str = ""
    schema: str = SCHEMA
    source: dict[str, Any] = field(default_factory=dict)  # {kind, ref, media_sha256, ...}
    config: dict[str, Any] = field(default_factory=dict)  # PipelineConfig snapshot
    duration_s: float = 0.0
    audio_only: bool = False
    summary: str = ""
    key_points: list[str] = field(default_factory=list)
    transcript: list[Segment] = field(default_factory=list)
    sections: list[Section] = field(default_factory=list)
    groups: list[Group] = field(default_factory=list)

    # ---- section/group navigation -------------------------------------------------
    def section(self, section_id: str) -> Optional[Section]:
        return next((s for s in self.sections if s.id == section_id), None)

    def sections_in(self, group: Group) -> list[Section]:
        return [s for sid in group.section_ids if (s := self.section(sid))]

    # ---- serialisation ----------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "title": self.title,
            "source": self.source,
            "config": self.config,
            "duration_s": self.duration_s,
            "audio_only": self.audio_only,
            "summary": self.summary,
            "key_points": list(self.key_points),
            "transcript": [s.to_dict() for s in self.transcript],
            "sections": [s.to_dict() for s in self.sections],
            "groups": [g.to_dict() for g in self.groups],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Notes":
        return cls(
            schema=d.get("schema", SCHEMA),
            title=d.get("title", ""),
            source=d.get("source", {}) or {},
            config=d.get("config", {}) or {},
            duration_s=float(d.get("duration_s", 0.0)),
            audio_only=bool(d.get("audio_only", False)),
            summary=d.get("summary", ""),
            key_points=list(d.get("key_points", [])),
            transcript=[Segment.from_dict(x) for x in d.get("transcript", [])],
            sections=[Section.from_dict(x) for x in d.get("sections", [])],
            groups=[Group.from_dict(x) for x in d.get("groups", [])],
        )

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str) -> "Notes":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
