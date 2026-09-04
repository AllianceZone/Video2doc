"""PowerPoint renderers.

  - ``build_sections_pptx`` : one "takeaways" slide per summary group, then one
    slide per nested section (image(s) + audio note + transcript).
  - ``build_frames_pptx``   : one slide per kept frame.
  - ``build_audio_pptx``    : paginated transcript slides for audio-only input.

Every one of these paginates onto extra slides rather than truncating with a
"see the Word doc" pointer -- the deck is meant to stand on its own. Backchannel
filler ("Right.", "Okay.", "Yes, yes, yes.") is dropped from the *displayed*
transcript bullets here, since it reads as noise on a slide; the Word doc still
carries the complete, verbatim transcript.

Palette avoids AI-slide-deck cliches: no accent stripes, no default blue.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from ..log import get_logger
from ..sections import _segments_in_window
from ..timecode import frame_start_seconds, seconds_to_hhmmss
from ..transcribe import split_sentences

logger = get_logger("render.pptx")

Segment = dict

COLOR_BG = RGBColor(0xFF, 0xFF, 0xFF)
COLOR_TITLE = RGBColor(0x1B, 0x2A, 0x41)
COLOR_BODY = RGBColor(0x33, 0x38, 0x40)
COLOR_ACCENT = RGBColor(0x2E, 0x6B, 0x5E)
COLOR_CARD_BG = RGBColor(0xF4, 0xF6, 0xF5)
COLOR_MUTED = RGBColor(0x76, 0x7E, 0x87)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def _segment_texts_between(segments: list[Segment], start: float, end: float) -> list[str]:
    return [s["text"] for s in _segments_in_window(segments, start, end)]


# ---------------------------------------------------------------------------
# Filler filtering (slide display only -- the Word doc keeps the verbatim transcript)
# ---------------------------------------------------------------------------

_FILLER_WORDS = {
    "yes", "yeah", "yea", "yep", "yup", "no", "nope", "okay", "ok", "kay", "right",
    "understood", "sure", "correct", "fine", "good", "great", "perfect", "cool",
    "exactly", "true", "hmm", "hm", "alright", "nice", "ya",
}
_FILLER_PHRASES = {
    "all right", "got it", "i see", "of course", "thank you", "thanks", "no problem",
    "sounds good", "makes sense", "i understand", "uh huh", "mm hmm", "fair enough",
}
_PUNCT_RE = re.compile(r"[^\w\s]")


def _is_filler_sentence(sentence: str) -> bool:
    """True for a standalone backchannel/acknowledgment line -- "Right.",
    "Understood.", "Yes, yes, yes.", "Okay okay." -- with no substance of its
    own. A sentence that merely *starts* with "Yes" but goes on to say
    something is kept."""
    norm = _PUNCT_RE.sub(" ", sentence).strip().lower()
    if not norm:
        return True
    if norm in _FILLER_PHRASES:
        return True
    words = norm.split()
    return bool(words) and len(words) <= 6 and all(w in _FILLER_WORDS for w in words)


def _drop_filler(sentences: list[str]) -> list[str]:
    return [s for s in sentences if not _is_filler_sentence(s)]


# ---------------------------------------------------------------------------
# Low-level slide helpers
# ---------------------------------------------------------------------------

def _new_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def _blank_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = COLOR_BG
    return slide


def _add_textbox(slide, left, top, width, height, text, size=18, bold=False,
                 color=COLOR_BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font_name="Calibri"):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font_name
    return box


def _add_bullets(slide, left, top, width, height, items: list[str], size=16,
                 color=COLOR_BODY, font_name="Calibri", space_after=10):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        run = p.add_run()
        run.text = f"•  {item}"
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.name = font_name
    return box


def _add_card(slide, left, top, width, height, fill=COLOR_CARD_BG):
    from pptx.enum.shapes import MSO_SHAPE

    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0].rstrip(",.;: ") + "…"


def _bullet_font_size(texts: list[str]) -> int:
    total = sum(len(t) for t in texts)
    if total > 650:
        return 12
    if total > 400:
        return 13
    return 14


def _paginate_items(items: list[str], max_chars: int = 750, max_items: int = 6) -> list[list[str]]:
    """Split ``items`` into slide-sized pages by character budget and count.
    Every item ends up on some page -- nothing is ever dropped or replaced with
    a "see elsewhere" placeholder; callers add one slide per page instead."""
    pages: list[list[str]] = []
    current: list[str] = []
    current_chars = 0
    for item in items:
        if current and (len(current) >= max_items or current_chars + len(item) > max_chars):
            pages.append(current)
            current, current_chars = [], 0
        current.append(item)
        current_chars += len(item)
    if current:
        pages.append(current)
    return pages or [[]]


def _page_title(base: str, page_num: int, total_pages: int) -> str:
    return base if total_pages == 1 else f"{base}  ({page_num}/{total_pages})"


# ---------------------------------------------------------------------------
# Shared front-matter slides
# ---------------------------------------------------------------------------

def _add_title_slide(prs: Presentation, video_title: str, count: int, kind: str = "key frames"):
    slide = _blank_slide(prs)
    _add_textbox(slide, Inches(1), Inches(2.7), Inches(11.3), Inches(1.4),
                 video_title.replace("_", " "), size=40, bold=True, color=COLOR_TITLE)
    _add_textbox(slide, Inches(1), Inches(3.9), Inches(11.3), Inches(0.6),
                 f"Video walkthrough  •  {count} {kind}  •  auto-generated report",
                 size=18, color=COLOR_MUTED)


def _add_summary_slides(prs: Presentation, summary: str):
    """Paginated across sentence boundaries -- a long summary gets a "Summary
    (2/2)" continuation slide instead of being cut off."""
    if not summary:
        return
    sentences = split_sentences(summary) or [summary]
    pages = _paginate_items(sentences, max_chars=900, max_items=20)
    for i, page in enumerate(pages, 1):
        text = " ".join(page)
        font_size = 20 if len(text) <= 700 else (18 if len(text) <= 1000 else 17)
        slide = _blank_slide(prs)
        _add_textbox(slide, Inches(0.7), Inches(0.6), Inches(11.9), Inches(0.8),
                     _page_title("Summary", i, len(pages)), size=32, bold=True, color=COLOR_TITLE)
        _add_card(slide, Inches(0.7), Inches(1.6), Inches(11.9), Inches(5.2))
        _add_textbox(slide, Inches(1.1), Inches(2.0), Inches(11.1), Inches(4.4),
                     text, size=font_size, color=COLOR_BODY)


def _add_key_points_slides(prs: Presentation, key_points: list[str]):
    if not key_points:
        return
    pages = _paginate_items(key_points, max_chars=1100, max_items=8)
    for i, page in enumerate(pages, 1):
        total = sum(len(t) for t in page)
        font_size = 17 if total <= 700 else (15 if total <= 1000 else 13)
        slide = _blank_slide(prs)
        _add_textbox(slide, Inches(0.7), Inches(0.6), Inches(11.9), Inches(0.8),
                     _page_title("Key Points", i, len(pages)), size=32, bold=True, color=COLOR_TITLE)
        _add_card(slide, Inches(0.7), Inches(1.6), Inches(11.9), Inches(5.2))
        _add_bullets(slide, Inches(1.1), Inches(2.0), Inches(11.1), Inches(4.4),
                     page, size=font_size, space_after=10)


# ---------------------------------------------------------------------------
# Section report
# ---------------------------------------------------------------------------

def _add_audio_icon(slide, audio_path: Path, left, top, size=Inches(0.55)) -> bool:
    """Embed a playable audio clip (click-to-play). ``add_movie`` handles short
    audio too. Falls back to a text label if embedding fails."""
    try:
        slide.shapes.add_movie(str(audio_path), left, top, size, size,
                               poster_frame_image=None, mime_type="audio/mpeg")
        return True
    except Exception as e:
        logger.warning(f"Could not embed audio {audio_path}, using text label: {e}")
        _add_textbox(slide, left, top, Inches(3.0), Inches(0.4),
                     f"\U0001f50a {Path(audio_path).name}", size=12, color=COLOR_ACCENT)
        return False


def _draw_section_images(slide, images: list[Path]):
    img_left, img_top = Inches(0.6), Inches(1.0)
    img_area_w, img_area_h = Inches(6.4), Inches(6.05)
    if not images:
        return
    n = len(images)
    slot_h = img_area_h / n if n > 1 else img_area_h
    for idx, img in enumerate(images):
        try:
            with Image.open(img) as im:
                iw, ih = im.size
            gap = Inches(0.15) if n > 1 else 0
            box_w, box_h = img_area_w, int(slot_h) - gap
            if (iw / ih) > (box_w / box_h):
                draw_w = box_w
                draw_h = Inches(box_w / (iw / ih) / Inches(1))
            else:
                draw_h = box_h
                draw_w = Inches(box_h * (iw / ih) / Inches(1))
            left = img_left + (box_w - draw_w) / 2
            top = img_top + int(idx * slot_h) + (box_h - draw_h) / 2
            slide.shapes.add_picture(str(img), left, top, width=draw_w, height=draw_h)
        except Exception as e:
            logger.warning(f"Could not insert image {img}: {e}")


def _add_section_slides(prs: Presentation, images: list[Path], audio_path, start: float, end: float,
                        transcript_text: str):
    """One slide per section, continuing onto extra slides (image repeated,
    audio note only on the first) rather than truncating the transcript."""
    content = _drop_filler(split_sentences(transcript_text)) if transcript_text else []
    pages = _paginate_items(content, max_chars=1150, max_items=11) if content else [[]]
    header = f"[{seconds_to_hhmmss(start)} – {seconds_to_hhmmss(end)}]"
    text_left = Inches(7.3)

    for i, page in enumerate(pages, 1):
        slide = _blank_slide(prs)
        _add_textbox(slide, Inches(0.6), Inches(0.35), Inches(11.5), Inches(0.55),
                     _page_title(header, i, len(pages)), size=19, bold=True, color=COLOR_ACCENT)
        _draw_section_images(slide, images)

        if i == 1 and audio_path:
            _add_audio_icon(slide, audio_path, text_left, Inches(1.0))
            _add_textbox(slide, text_left + Inches(0.75), Inches(1.08), Inches(3.5), Inches(0.4),
                         "Audio note", size=12, color=COLOR_MUTED)

        card_top = Inches(1.75)
        _add_card(slide, text_left, card_top, Inches(5.45), Inches(5.3))
        if page:
            total = sum(len(t) for t in page)
            font_size = 14 if total <= 700 else (13 if total <= 950 else 11)
            _add_bullets(slide, text_left + Inches(0.3), card_top + Inches(0.3), Inches(4.85), Inches(4.7),
                         page, size=font_size, space_after=8)
        elif i == 1:
            message = ("(brief exchange, no additional detail)" if transcript_text
                       else "(no speech detected in this section)")
            _add_textbox(slide, text_left + Inches(0.3), card_top + Inches(0.3), Inches(4.85), Inches(1.0),
                         message, size=13, color=COLOR_MUTED)


def _add_group_takeaways_slides(prs: Presentation, start: float, end: float,
                                summary: str, key_points: list[str]):
    if not summary and not key_points:
        return
    header = f"[{seconds_to_hhmmss(start)} – {seconds_to_hhmmss(end)}]"

    if not key_points:
        slide = _blank_slide(prs)
        _add_textbox(slide, Inches(0.7), Inches(0.5), Inches(11.9), Inches(0.7),
                     header, size=26, bold=True, color=COLOR_TITLE)
        _add_card(slide, Inches(0.7), Inches(1.35), Inches(11.9), Inches(5.7))
        _add_textbox(slide, Inches(1.1), Inches(1.7), Inches(11.1), Inches(5.1),
                     _truncate_text(summary, 1200), size=16, color=COLOR_BODY)
        return

    if not summary:
        pages = _paginate_items(key_points, max_chars=1300, max_items=10)
        for i, page in enumerate(pages, 1):
            slide = _blank_slide(prs)
            _add_textbox(slide, Inches(0.7), Inches(0.5), Inches(11.9), Inches(0.7),
                         _page_title(header, i, len(pages)), size=26, bold=True, color=COLOR_TITLE)
            _add_card(slide, Inches(0.7), Inches(1.35), Inches(11.9), Inches(5.7))
            _add_bullets(slide, Inches(1.1), Inches(1.7), Inches(11.1), Inches(5.1),
                         page, size=16 if sum(len(t) for t in page) <= 600 else 14, space_after=10)
        return

    # both summary and key points -- summary repeats on every continuation slide for context
    pages = _paginate_items(key_points, max_chars=650, max_items=6)
    fitted_summary = _truncate_text(summary, 650)
    for i, page in enumerate(pages, 1):
        slide = _blank_slide(prs)
        _add_textbox(slide, Inches(0.7), Inches(0.5), Inches(11.9), Inches(0.7),
                     _page_title(header, i, len(pages)), size=26, bold=True, color=COLOR_TITLE)
        summary_h = Inches(2.15)
        _add_card(slide, Inches(0.7), Inches(1.35), Inches(11.9), summary_h)
        _add_textbox(slide, Inches(1.1), Inches(1.6), Inches(11.1), summary_h - Inches(0.5),
                     fitted_summary, size=15 if len(fitted_summary) <= 350 else 13, color=COLOR_BODY)
        kp_top = Inches(1.35) + summary_h + Inches(0.2)
        kp_h = Inches(7.5) - kp_top - Inches(0.4)
        _add_card(slide, Inches(0.7), kp_top, Inches(11.9), kp_h)
        _add_bullets(slide, Inches(1.1), kp_top + Inches(0.25), Inches(11.1), kp_h - Inches(0.4),
                     page, size=14 if sum(len(t) for t in page) <= 400 else 12, space_after=8)


def build_sections_pptx(groups: list[dict], video_title: str, output_path: Path,
                        overall_summary: str = "", overall_key_points: Optional[list[str]] = None) -> Path:
    """One takeaways slide per group (skipped if nothing to distill), then one
    slide per nested section. Each section dict carries ``images`` (list[Path]),
    ``audio_clip`` (Path | None), ``transcript_text`` (str)."""
    total_sections = sum(len(g["sections"]) for g in groups)
    prs = _new_presentation()
    _add_title_slide(prs, video_title, total_sections, kind="sections")
    _add_summary_slides(prs, overall_summary)
    _add_key_points_slides(prs, overall_key_points or [])

    for group in groups:
        _add_group_takeaways_slides(prs, group["start"], group["end"],
                                    group.get("summary", ""), group.get("key_points", []))
        for section in group["sections"]:
            _add_section_slides(prs, images=section.get("images", []),
                                audio_path=section.get("audio_clip"),
                                start=section["start"], end=section["end"],
                                transcript_text=section.get("transcript_text", ""))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    logger.info(f"Saved sectioned PowerPoint deck: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Per-frame report
# ---------------------------------------------------------------------------

def _add_frame_slides(prs: Presentation, frame_path: Path, timestamp: float, texts: list[str]):
    pages = _paginate_items(texts, max_chars=850, max_items=7) if texts else [[]]
    header = f"[{seconds_to_hhmmss(timestamp)}]"

    for i, page in enumerate(pages, 1):
        slide = _blank_slide(prs)
        _add_textbox(slide, Inches(0.6), Inches(0.4), Inches(11.5), Inches(0.6),
                     _page_title(header, i, len(pages)), size=20, bold=True, color=COLOR_ACCENT)
        img_box_left, img_box_top = Inches(0.6), Inches(1.15)
        img_box_w, img_box_h = Inches(6.6), Inches(5.9)
        try:
            with Image.open(frame_path) as im:
                iw, ih = im.size
            if (iw / ih) > (img_box_w / img_box_h):
                draw_w = img_box_w
                draw_h = Inches(img_box_w / (iw / ih) / Inches(1))
            else:
                draw_h = img_box_h
                draw_w = Inches(img_box_h * (iw / ih) / Inches(1))
            left = img_box_left + (img_box_w - draw_w) / 2
            top = img_box_top + (img_box_h - draw_h) / 2
            slide.shapes.add_picture(str(frame_path), left, top, width=draw_w, height=draw_h)
        except Exception as e:
            logger.warning(f"Could not insert image {frame_path}: {e}")

        text_left = Inches(7.5)
        _add_card(slide, text_left, Inches(1.15), Inches(5.25), Inches(5.9))
        if page:
            _add_bullets(slide, text_left + Inches(0.35), Inches(1.5), Inches(4.55), Inches(5.2),
                         page, size=_bullet_font_size(page), space_after=8)
        elif i == 1:
            message = ("(brief exchange, no additional detail)" if texts
                       else "(no speech detected in this interval)")
            _add_textbox(slide, text_left + Inches(0.35), Inches(1.5), Inches(4.55), Inches(1.0),
                         message, size=14, color=COLOR_MUTED)


def build_frames_pptx(frame_paths: list[Path], segments: list[Segment], video_title: str,
                      output_path: Path, summary: str = "",
                      key_points: Optional[list[str]] = None,
                      text_overrides: Optional[dict[str, str]] = None) -> Path:
    frame_paths = sorted(frame_paths, key=frame_start_seconds)
    prs = _new_presentation()
    _add_title_slide(prs, video_title, len(frame_paths))
    _add_summary_slides(prs, summary)
    _add_key_points_slides(prs, key_points or [])

    for i, frame_path in enumerate(frame_paths):
        start_ts = frame_start_seconds(frame_path)
        end_ts = frame_start_seconds(frame_paths[i + 1]) if i + 1 < len(frame_paths) else start_ts + 3600
        if text_overrides is not None and frame_path.name in text_overrides:
            texts = [ln.strip() for ln in text_overrides[frame_path.name].splitlines() if ln.strip()]
        else:
            texts = _drop_filler(_segment_texts_between(segments, start_ts, end_ts))
        _add_frame_slides(prs, frame_path, start_ts, texts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    logger.info(f"Saved PowerPoint deck: {output_path}")
    return output_path


def build_audio_pptx(segments: list[Segment], video_title: str, output_path: Path,
                     summary: str = "", key_points: Optional[list[str]] = None,
                     transcript_text_override: Optional[str] = None) -> Path:
    prs = _new_presentation()
    _add_title_slide(prs, video_title, 0, kind="transcript")
    _add_summary_slides(prs, summary)
    _add_key_points_slides(prs, key_points or [])

    if transcript_text_override is not None:
        items = [ln.strip() for ln in transcript_text_override.splitlines() if ln.strip()]
    else:
        items = [f"[{seconds_to_hhmmss(seg['start'])}]  {txt}"
                 for seg in segments if (txt := seg["text"].strip()) and not _is_filler_sentence(txt)]
    pages = _paginate_items(items, max_chars=1500, max_items=10)
    for i, page_items in enumerate(pages, 1):
        slide = _blank_slide(prs)
        _add_textbox(slide, Inches(0.7), Inches(0.5), Inches(11.9), Inches(0.7),
                     _page_title("Transcript", i, len(pages)), size=26, bold=True, color=COLOR_TITLE)
        _add_card(slide, Inches(0.7), Inches(1.35), Inches(11.9), Inches(5.7))
        total = sum(len(t) for t in page_items)
        font_size = 15 if total <= 500 else (13 if total <= 950 else 11)
        _add_bullets(slide, Inches(1.1), Inches(1.7), Inches(11.1), Inches(5.1),
                     page_items, size=font_size, space_after=8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    logger.info(f"Saved audio transcript PowerPoint deck: {output_path}")
    return output_path
