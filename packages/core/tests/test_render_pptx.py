"""Unit tests for the PowerPoint renderer's self-containment (no "see the Word
doc" references, long content paginates onto extra slides instead of being
truncated) and filler-line filtering."""

from pptx import Presentation

from v2d_core.render.pptx import (
    _is_filler_sentence,
    build_frames_pptx,
    build_sections_pptx,
)


def _all_text(pptx_path) -> str:
    prs = Presentation(str(pptx_path))
    chunks = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                chunks.append(shape.text_frame.text)
    return "\n".join(chunks)


def test_is_filler_sentence():
    filler = ["Right.", "Okay.", "Understood.", "Yes.", "Yes, yes, yes.", "Okay okay.",
              "All right.", "Got it.", "Sure.", "No.", "Thanks."]
    substantive = [
        "Yes, that's correct, we should proceed with option B.",
        "We need to finalize the budget by Friday.",
        "Right, so the requisition converts into a purchase order automatically.",
    ]
    for s in filler:
        assert _is_filler_sentence(s), f"expected filler: {s!r}"
    for s in substantive:
        assert not _is_filler_sentence(s), f"expected NOT filler: {s!r}"


def test_sections_pptx_has_no_cross_document_reference(tmp_path):
    long_transcript = " ".join(
        f"This is substantive sentence number {i} describing a specific budget line item in detail."
        for i in range(30)
    )
    groups = [{
        "start": 0.0, "end": 120.0, "summary": "", "key_points": [],
        "sections": [{
            "start": 0.0, "end": 120.0, "images": [], "audio_clip": None,
            "transcript_text": long_transcript,
        }],
    }]
    long_overall_kp = [f"Overall key point number {i} with enough text to add up." for i in range(20)]
    out = build_sections_pptx(groups, "Test", tmp_path / "out.pptx",
                              overall_summary="", overall_key_points=long_overall_kp)

    text = _all_text(out)
    assert "Word doc" not in text and "see the" not in text.lower()

    # the long section transcript must have forced at least one continuation slide
    prs = Presentation(str(out))
    section_slides = [
        s for s in prs.slides
        if any(sh.has_text_frame and sh.text_frame.text.startswith("[00:00:00") for sh in s.shapes)
    ]
    assert len(section_slides) >= 2, "expected the long transcript to spill onto a continuation slide"


def test_sections_pptx_drops_filler_but_keeps_substance(tmp_path):
    groups = [{
        "start": 0.0, "end": 30.0, "summary": "", "key_points": [],
        "sections": [{
            "start": 0.0, "end": 30.0, "images": [], "audio_clip": None,
            "transcript_text": "Right. Yes, yes, yes. We should move the budget forward by thirty percent next quarter. Okay.",
        }],
    }]
    out = build_sections_pptx(groups, "Test", tmp_path / "out.pptx")
    text = _all_text(out)
    assert "move the budget forward by thirty percent" in text
    assert "Right." not in text
    assert "Yes, yes, yes." not in text


def test_frames_pptx_no_cross_document_reference(tmp_path, tmp_path_factory):
    from PIL import Image

    frame_dir = tmp_path_factory.mktemp("frames")
    frame_path = frame_dir / "frame_00-00-00.jpg"
    Image.new("RGB", (64, 64), "white").save(frame_path)

    segments = [{"start": float(i), "end": float(i) + 0.9,
                "text": f"Substantive detail line number {i} about a specific topic."} for i in range(15)]
    out = build_frames_pptx([frame_path], segments, "Test", tmp_path / "out.pptx")
    text = _all_text(out)
    assert "Word doc" not in text and "see the" not in text.lower()
