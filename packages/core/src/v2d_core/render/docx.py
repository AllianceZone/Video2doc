"""Word renderers.

  - ``build_sections_docx`` : the "4-part" report -- per summary group, its
    takeaways, then each nested section's image(s) + audio-note link + transcript.
  - ``build_frames_docx``   : the classic one-entry-per-frame report.
  - ``build_audio_docx``    : audio-only input -- summary + timestamped transcript.

Ported from ``video2notes/pipeline/notes.py`` + ``video2doc/src/docx_builder.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..log import get_logger
from ..sections import _segments_in_window
from ..timecode import frame_start_seconds, seconds_to_hhmmss

logger = get_logger("render.docx")

Segment = dict


def _add_hyperlink(paragraph, text: str, target_path: str) -> None:
    """python-docx has no hyperlink API -- add a relative-path external link so
    clicking "Play audio note" in Word opens the clip travelling alongside the
    document."""
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml.ns import qn
    from docx.oxml.shared import OxmlElement

    r_id = paragraph.part.relate_to(target_path, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "2E6B5E")
    rpr.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rpr.append(underline)
    run.append(rpr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def build_sections_docx(groups: list[dict], video_title: str, output_path: Path,
                        overall_summary: str = "", overall_key_points: Optional[list[str]] = None,
                        image_width_inches: float = 5.5) -> Path:
    """Each section dict must carry ``images`` (list[Path]), ``audio_clip``
    (Path | None), ``transcript_text`` (str)."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    total_sections = sum(len(g["sections"]) for g in groups)
    doc = Document()
    doc.add_heading(video_title, level=0).alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(f"Auto-generated report  •  {total_sections} sections").alignment = \
        WD_ALIGN_PARAGRAPH.CENTER

    if overall_summary:
        doc.add_heading("Overall Summary", level=1)
        doc.add_paragraph(overall_summary)
    if overall_key_points:
        doc.add_heading("Overall Key Points", level=1)
        for kp in overall_key_points:
            doc.add_paragraph(kp, style="List Bullet")

    doc.add_page_break()
    counter = 0
    for gi, group in enumerate(groups, 1):
        if group.get("summary") or group.get("key_points"):
            doc.add_heading(f"[{seconds_to_hhmmss(group['start'])} – {seconds_to_hhmmss(group['end'])}]",
                            level=1)
            if group.get("summary"):
                doc.add_paragraph(group["summary"]).paragraph_format.space_after = Pt(4)
            if group.get("key_points"):
                run = doc.add_paragraph().add_run("Key Takeaways")
                run.bold = True
                run.font.color.rgb = RGBColor(0x2E, 0x6B, 0x5E)
                for kp in group["key_points"]:
                    doc.add_paragraph(kp, style="List Bullet")
            doc.add_paragraph("").paragraph_format.space_after = Pt(2)

        for section in group["sections"]:
            counter += 1
            doc.add_heading(
                f"Section {counter}  ·  [{seconds_to_hhmmss(section['start'])} – "
                f"{seconds_to_hhmmss(section['end'])}]", level=2)
            for img in section.get("images", []):
                try:
                    doc.add_picture(str(img), width=Inches(image_width_inches))
                except Exception as e:
                    logger.warning(f"Could not insert image {img}: {e}")
            audio_clip = section.get("audio_clip")
            if audio_clip:
                p = doc.add_paragraph()
                _add_hyperlink(p, f"\U0001f50a Play audio note ({Path(audio_clip).name})",
                               f"audio_notes/{Path(audio_clip).name}")
                p.paragraph_format.space_after = Pt(6)
            text = section.get("transcript_text", "")
            if text:
                doc.add_paragraph(text).paragraph_format.space_after = Pt(8)
            else:
                doc.add_paragraph("(no speech detected in this section)").paragraph_format.space_after = Pt(8)

        if gi < len(groups):
            doc.add_paragraph("").paragraph_format.space_after = Pt(4)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    logger.info(f"Saved sectioned Word document: {output_path}")
    return output_path


def build_frames_docx(frame_paths: list[Path], segments: list[Segment], video_title: str,
                      output_path: Path, image_width_inches: float = 6.0,
                      summary: str = "", key_points: Optional[list[str]] = None,
                      text_overrides: Optional[dict[str, str]] = None) -> Path:
    """Classic report: title/summary/key points, then for each kept frame the
    image followed by the transcript spoken in that window. ``text_overrides``
    (``{frame_filename: text}``) replaces the derived text for those frames --
    used by the Streamlit review/edit flow."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    frame_paths = sorted(frame_paths, key=frame_start_seconds)
    doc = Document()
    doc.add_heading(video_title, level=0).alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(f"Auto-generated frame + transcript report ({len(frame_paths)} frames)").alignment = \
        WD_ALIGN_PARAGRAPH.CENTER

    if summary:
        doc.add_heading("Summary", level=1)
        doc.add_paragraph(summary)
    if key_points:
        doc.add_heading("Key Points", level=1)
        for kp in key_points:
            doc.add_paragraph(kp, style="List Bullet")

    doc.add_page_break()
    for i, frame_path in enumerate(frame_paths):
        start_ts = frame_start_seconds(frame_path)
        end_ts = frame_start_seconds(frame_paths[i + 1]) if i + 1 < len(frame_paths) else start_ts + 3600
        doc.add_heading(f"[{seconds_to_hhmmss(start_ts)}]", level=2)
        try:
            doc.add_picture(str(frame_path), width=Inches(image_width_inches))
        except Exception as e:
            logger.warning(f"Could not insert image {frame_path}: {e}")
            doc.add_paragraph(f"(Image could not be inserted: {frame_path.name})")

        if text_overrides is not None and frame_path.name in text_overrides:
            text = text_overrides[frame_path.name]
        else:
            text = " ".join(
                s["text"].strip() for s in _segments_in_window(segments, start_ts, end_ts)).strip()
        if text:
            for line in (ln.strip() for ln in text.splitlines() if ln.strip()):
                doc.add_paragraph(line).paragraph_format.space_after = Pt(6)
        else:
            doc.add_paragraph("(no speech detected in this interval)").paragraph_format.space_after = Pt(18)
        if i < len(frame_paths) - 1:
            doc.add_paragraph("").paragraph_format.space_after = Pt(6)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    logger.info(f"Saved Word document: {output_path}")
    return output_path


def build_audio_docx(segments: list[Segment], video_title: str, output_path: Path,
                     summary: str = "", key_points: Optional[list[str]] = None,
                     transcript_text_override: Optional[str] = None) -> Path:
    """Audio-only input: title, summary, key points, full timestamped transcript.
    ``transcript_text_override`` (one paragraph per line) replaces the derived
    transcript -- used by the Streamlit review/edit flow."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt

    doc = Document()
    doc.add_heading(video_title, level=0).alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Auto-generated audio transcript report").alignment = WD_ALIGN_PARAGRAPH.CENTER

    if summary:
        doc.add_heading("Summary", level=1)
        doc.add_paragraph(summary)
    if key_points:
        doc.add_heading("Key Points", level=1)
        for kp in key_points:
            doc.add_paragraph(kp, style="List Bullet")

    doc.add_page_break()
    doc.add_heading("Full Transcript", level=1)
    if transcript_text_override is not None:
        for line in (ln.strip() for ln in transcript_text_override.splitlines() if ln.strip()):
            doc.add_paragraph(line).paragraph_format.space_after = Pt(8)
    else:
        for seg in segments:
            text = seg["text"].strip()
            if not text:
                continue
            p = doc.add_paragraph()
            p.add_run(f"[{seconds_to_hhmmss(seg['start'])}]  ").bold = True
            p.add_run(text)
            p.paragraph_format.space_after = Pt(8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    logger.info(f"Saved audio transcript Word document: {output_path}")
    return output_path
