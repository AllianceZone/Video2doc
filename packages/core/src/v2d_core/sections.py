"""Group deduped frames into topically-coherent *sections*, then group those
sections again so summaries have enough material to actually compress.

Two consecutive frames merge into the same section when the transcript spoken
around them is similar (TF-IDF cosine) *and* they're close in time -- five
frames of someone talking through the same slide become one section, not five
near-identical report entries.

Kept in lockstep with ``video2doc/src/semantic_chunker.py`` (same thresholds,
same rationale) -- change one, change both.
"""

from __future__ import annotations

from pathlib import Path

from .log import get_logger
from .timecode import frame_start_seconds

logger = get_logger("sections")

Segment = dict  # {"start", "end", "text"}


def _segments_in_window(segments: list[Segment], start: float, end: float) -> list[Segment]:
    """Transcript segments belonging to the time window ``[start, end)``.

    A segment is "owned" by the window its *start* falls in, so each sentence is
    attributed to exactly one section in the normal case. But a single Whisper /
    merged segment routinely runs 30-60s while frames -- and therefore section
    boundaries -- change every few seconds; a window that no segment *starts* in
    would otherwise render as "(no speech detected in this section)" even though
    someone is still talking over it, so it falls back to any overlapping segment.
    """
    owned = [s for s in segments if start <= s["start"] < end]
    if owned:
        return owned
    return [s for s in segments if s["start"] < end and s.get("end", s["start"]) > start]


def compute_sections(frame_paths: list[Path], segments: list[Segment],
                     similarity_threshold: float = 0.15, max_chunk_seconds: float = 60.0,
                     max_frames_per_chunk: int = 4) -> list[dict]:
    """Returns a list of section dicts::

        {"start", "end", "frames": [Path, ...], "segments": [Segment, ...]}

    ``frames`` holds every original frame in the section (chronological);
    ``segments`` holds the transcript in ``[start, end)`` (see
    :func:`_segments_in_window`).
    """
    frame_paths = sorted(frame_paths, key=frame_start_seconds)
    if not frame_paths:
        return []

    # transcript window per frame, for the similarity comparison
    frame_texts: list[str] = []
    for i, f in enumerate(frame_paths):
        start = frame_start_seconds(f)
        end = frame_start_seconds(frame_paths[i + 1]) if i + 1 < len(frame_paths) else start + 3600
        frame_texts.append(" ".join(s["text"] for s in _segments_in_window(segments, start, end)))

    similarity = _pairwise_similarity(frame_texts)

    chunks: list[list[Path]] = [[frame_paths[0]]]
    for i in range(1, len(frame_paths)):
        cur = chunks[-1]
        time_ok = (frame_start_seconds(frame_paths[i]) - frame_start_seconds(cur[0])) <= max_chunk_seconds
        size_ok = len(cur) < max_frames_per_chunk
        sim_ok = similarity[i - 1][i] >= similarity_threshold if similarity is not None else False
        if time_ok and size_ok and sim_ok:
            cur.append(frame_paths[i])
        else:
            chunks.append([frame_paths[i]])

    result = []
    for i, chunk_frames in enumerate(chunks):
        start = frame_start_seconds(chunk_frames[0])
        end = frame_start_seconds(chunks[i + 1][0]) if i + 1 < len(chunks) else start + 3600
        result.append({
            "start": start, "end": end, "frames": chunk_frames,
            "segments": _segments_in_window(segments, start, end),
        })

    logger.info(f"Grouped {len(frame_paths)} frames into {len(result)} sections "
                f"(similarity_threshold={similarity_threshold}, max_chunk_seconds={max_chunk_seconds})")
    return result


def group_sections_for_summary(sections: list[dict], group_size: int = 6,
                               max_group_seconds: float = 180.0) -> list[dict]:
    """Combine consecutive sections into larger *summary groups* so summaries
    are generated from enough transcript to actually compress something.

    The fine-grained sections (with their own frames/audio/transcript) are kept
    nested inside each group unchanged -- grouping only affects where the
    *summary* is generated and shown.

    Returns: ``{"start", "end", "sections": [...], "segments": [...]}`` where
    ``segments`` is every distinct transcript segment across the group.
    """
    if not sections:
        return []

    groups: list[list[dict]] = [[sections[0]]]
    for s in sections[1:]:
        current = groups[-1]
        span = s["end"] - current[0]["start"]
        if len(current) >= group_size or span > max_group_seconds:
            groups.append([s])
        else:
            current.append(s)

    result = []
    for g in groups:
        # A segment that spans a section boundary is carried by both sections
        # (see _segments_in_window); dedupe so summarization doesn't see it twice.
        seen: set = set()
        segments: list[Segment] = []
        for section in g:
            for seg in section["segments"]:
                key = (seg["start"], seg["end"], seg["text"])
                if key not in seen:
                    seen.add(key)
                    segments.append(seg)
        result.append({"start": g[0]["start"], "end": g[-1]["end"], "sections": g, "segments": segments})

    logger.info(f"Grouped {len(sections)} sections into {len(result)} summary groups "
                f"(group_size={group_size}, max_group_seconds={max_group_seconds})")
    return result


def representative_images(section: dict) -> list[Path]:
    """First + last frame of the section (deduped) -- the 'club two frames' rule."""
    frames = section["frames"]
    if len(frames) == 1 or frames[0] == frames[-1]:
        return [frames[0]]
    return [frames[0], frames[-1]]


def frame_text_map(frame_paths: list[Path], segments: list[Segment]) -> dict[str, str]:
    """``{frame_filename: transcript spoken between this frame and the next}``.

    Used by front ends that show/edit the transcript paired with each frame
    before export (the non-sectioned report path)."""
    frame_paths = sorted(frame_paths, key=frame_start_seconds)
    mapping: dict[str, str] = {}
    for i, f in enumerate(frame_paths):
        start = frame_start_seconds(f)
        end = frame_start_seconds(frame_paths[i + 1]) if i + 1 < len(frame_paths) else start + 3600
        mapping[Path(f).name] = " ".join(
            s["text"].strip() for s in _segments_in_window(segments, start, end)).strip()
    return mapping


def _pairwise_similarity(texts: list[str]):
    """Cosine similarity matrix over ``texts``. ``None`` on failure / not enough
    signal (callers then fall back to time-only grouping)."""
    if len(texts) < 2:
        return None
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        logger.warning("scikit-learn not available; sectioning falls back to time-only grouping.")
        return None

    if all(not t.strip() for t in texts):
        return None
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = vectorizer.fit_transform([t if t.strip() else " " for t in texts])
        return cosine_similarity(tfidf)
    except ValueError:
        # empty vocabulary (e.g. all-stopword transcript)
        return None
