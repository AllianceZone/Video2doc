#!/usr/bin/env python3
"""
Streamlit UI for video2doc.

Run with:
    streamlit run app.py

Workflow: configure in the sidebar -> run extraction/transcription/summary ->
review & edit frames/text/summary -> generate & download Word/PowerPoint.
"""

import os
import shutil
from pathlib import Path

import streamlit as st

from v2d_core.audio import extract_audio_clip, extract_audio_track, is_audio_file
from v2d_core.config import PipelineConfig
from v2d_core.log import configure_logging
from v2d_core.pipeline import RunContext, render_documents
from v2d_core.render import (
    build_audio_docx,
    build_audio_pptx,
    build_frames_docx,
    build_frames_pptx,
    build_sections_docx,
    build_sections_pptx,
    write_transcript_files,
)
from v2d_core.sections import (
    compute_sections,
    frame_text_map,
    group_sections_for_summary,
    representative_images,
)
from v2d_core.source import resolve_source
from v2d_core.summarize import get_summarizer, list_ollama_models, ollama_available, summarize_group
from v2d_core.timecode import seconds_to_hhmmss, slugify
from v2d_core.transcribe import (
    full_text,
    merge_into_sentences,
    parse_external_transcript,
    transcribe,
)
from v2d_core.types import Group, Notes, Section, Segment
from v2d_core.video import extract_frames, get_media_duration
from v2d_core.vision import deduplicate_frames


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _ollama_picker(key_prefix: str, default_model: str = "qwen2.5:3b"):
    """Host + model widgets for a summarizer set to 'ollama', with a live
    reachability check so the user isn't left guessing why it fell back to the
    local summarizer. Returns (model, host)."""
    host = st.text_input("Ollama host", value="http://localhost:11434", key=f"{key_prefix}_ollama_host")
    if ollama_available(host):
        models = list_ollama_models(host)
        st.caption(f"✅ Ollama detected" + (f" · {len(models)} model(s) pulled" if models else ""))
    else:
        models = []
        st.caption(
            "⚠️ Ollama not detected at this host — install from https://ollama.com, run it, then "
            f"`ollama pull {default_model}`. Falls back to the local extractive summarizer if unreachable."
        )
    if models:
        default_idx = models.index(default_model) if default_model in models else 0
        model = st.selectbox("Ollama model", models, index=default_idx, key=f"{key_prefix}_ollama_model")
    else:
        model = st.text_input("Ollama model", value=default_model, key=f"{key_prefix}_ollama_model_txt")
    return model, host


st.set_page_config(page_title="video2doc", page_icon="🎬", layout="wide")
configure_logging("INFO")

# ============================================================================
# STYLING
# ============================================================================
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
    html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif; }
    h1, h2, h3, .v2d-header h1 { font-family: 'Manrope', sans-serif; }

    .stApp {
        background: radial-gradient(circle at 15% 0%, #F3F7F5 0%, #FAFBFC 32%, #FAFBFC 100%);
    }
    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
    .block-container { padding-top: 2rem; max-width: 1180px; }

    /* ---------- Hero header ---------- */
    .v2d-header {
        position: relative;
        padding: 2.25rem 2.5rem;
        border-radius: 20px;
        background: linear-gradient(135deg, #16233A 0%, #1E4A3F 55%, #2E6B5E 100%);
        color: white;
        margin-bottom: 1.75rem;
        overflow: hidden;
        box-shadow: 0 10px 40px -12px rgba(20, 40, 35, 0.45);
    }
    .v2d-header::after {
        content: "";
        position: absolute; top: -60%; right: -10%;
        width: 420px; height: 420px; border-radius: 50%;
        background: radial-gradient(circle, rgba(255,255,255,0.10) 0%, rgba(255,255,255,0) 70%);
    }
    .v2d-header h1 {
        margin: 0; font-size: 2.1rem; font-weight: 800; letter-spacing: -0.02em;
        display: flex; align-items: center; gap: 0.6rem;
    }
    .v2d-header p {
        margin: 0.5rem 0 0 0; opacity: 0.88; font-size: 1.02rem; font-weight: 400;
        max-width: 640px; line-height: 1.5;
    }
    .v2d-badges { margin-top: 1.1rem; display: flex; gap: 0.5rem; flex-wrap: wrap; }
    .v2d-badge {
        font-size: 0.75rem; font-weight: 600; padding: 0.3rem 0.7rem;
        border-radius: 999px; background: rgba(255,255,255,0.12);
        border: 1px solid rgba(255,255,255,0.18); color: white;
    }

    /* ---------- Step indicator ---------- */
    .v2d-stepper { display: flex; align-items: center; margin-bottom: 1.75rem; }
    .v2d-stepnode {
        display: flex; align-items: center; gap: 0.55rem;
        font-size: 0.88rem; font-weight: 700; color: #9AA5AF;
    }
    .v2d-stepnode .dot {
        width: 28px; height: 28px; border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        background: #EDF0F2; color: #9AA5AF; font-size: 0.8rem; flex-shrink: 0;
        transition: all 0.2s ease;
    }
    .v2d-stepnode.active .dot { background: #2E6B5E; color: white; box-shadow: 0 0 0 4px #DCEFE9; }
    .v2d-stepnode.active { color: #16233A; }
    .v2d-stepnode.done .dot { background: #1B4D40; color: white; }
    .v2d-stepnode.done { color: #1B4D40; }
    .v2d-stepline { flex: 1; height: 2px; background: #E3E7EA; margin: 0 0.9rem; border-radius: 2px; }
    .v2d-stepline.done { background: #1B4D40; }

    /* ---------- Section headers ---------- */
    .v2d-sectiontitle {
        font-family: 'Manrope', sans-serif; font-size: 1.15rem; font-weight: 700;
        color: #16233A; margin: 0 0 0.9rem 0; display: flex; align-items: center; gap: 0.5rem;
    }

    /* ---------- Cards ---------- */
    .v2d-card {
        background: white; border: 1px solid #E9ECEE; border-radius: 14px;
        padding: 1.4rem 1.6rem; margin-bottom: 1.1rem;
        box-shadow: 0 1px 3px rgba(20,30,40,0.04);
    }
    div[data-testid="stExpander"] {
        border: 1px solid #E9ECEE !important; border-radius: 12px !important;
        background: white; box-shadow: 0 1px 2px rgba(20,30,40,0.03);
    }
    div[data-testid="stExpander"] summary { font-weight: 600; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 12px !important;
    }

    /* ---------- Buttons ---------- */
    .stButton > button {
        border-radius: 10px !important; font-weight: 600 !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2E6B5E 0%, #24564B 100%) !important;
        border: none !important; box-shadow: 0 2px 8px -2px rgba(46,107,94,0.5) !important;
    }
    .stButton > button[kind="primary"]:hover { transform: translateY(-1px); box-shadow: 0 4px 14px -2px rgba(46,107,94,0.6) !important; }
    .stButton > button[kind="secondary"] { border-color: #D8DCE0 !important; }
    .stDownloadButton > button {
        border-radius: 10px !important; font-weight: 600 !important;
    }
    .stDownloadButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2E6B5E 0%, #24564B 100%) !important;
        border: none !important;
    }

    /* ---------- Misc ---------- */
    .v2d-caption { color: #6B7580; font-size: 0.86rem; line-height: 1.5; }
    .v2d-pill {
        display: inline-block; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.02em;
        padding: 0.15rem 0.55rem; border-radius: 999px; background: #EAF3F0; color: #1B4D40;
        text-transform: uppercase; margin-left: 0.4rem;
    }
    hr { border-color: #E9ECEE !important; }
    div[data-testid="stFileUploaderDropzone"] {
        border-radius: 12px !important; background: #FAFBFC !important;
    }
</style>
""", unsafe_allow_html=True)

if "stage" not in st.session_state:
    st.session_state.stage = "setup"       # setup -> review -> done
if "data" not in st.session_state:
    st.session_state.data = {}

BASE_OUT = ensure_dir(Path("output"))
UPLOADS_DIR = ensure_dir(Path("_ui_uploads"))


def step_indicator():
    steps = [("Setup & Run", "setup"), ("Review & Edit", "review"), ("Export", "done")]
    order = {"setup": 0, "review": 1, "done": 2}
    current = order[st.session_state.stage]

    html = '<div class="v2d-stepper">'
    for i, (label, key) in enumerate(steps):
        idx = order[key]
        cls = "active" if idx == current else ("done" if idx < current else "")
        icon = "✓" if idx < current else str(idx + 1)
        html += f'<div class="v2d-stepnode {cls}"><span class="dot">{icon}</span><span>{label}</span></div>'
        if i < len(steps) - 1:
            line_cls = "done" if idx < current else ""
            html += f'<div class="v2d-stepline {line_cls}"></div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


st.markdown("""
<div class="v2d-header">
  <h1>🎬 video2doc</h1>
  <p>Turn a video or audio file into a polished Word doc and PowerPoint deck — topically
  grouped sections, audio notes, transcript, and AI-written summaries with key takeaways.</p>
  <div class="v2d-badges">
    <span class="v2d-badge">🖼️ Smart frame grouping</span>
    <span class="v2d-badge">🔊 Audio notes</span>
    <span class="v2d-badge">✨ AI summaries</span>
    <span class="v2d-badge">🎧 Video or audio-only</span>
  </div>
</div>
""", unsafe_allow_html=True)

step_indicator()

# ============================================================================
# SIDEBAR — all tunable settings
# ============================================================================
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    with st.expander("🖼️  Frame extraction", expanded=False):
        frame_mode = st.selectbox("Mode", ["hybrid", "fixed", "scene"], index=0,
                                   help="hybrid = fixed interval + scene-change detection")
        interval_seconds = st.number_input("Interval (seconds)", min_value=1, max_value=120, value=5)
        scene_threshold = st.slider("Scene sensitivity", 10.0, 50.0, 27.0,
                                     help="Lower = more scene changes detected")
        image_format = st.selectbox("Image format", ["jpg", "png"], index=0)
        jpg_quality = st.slider("JPEG quality", 50, 100, 95)

    with st.expander("🧹  Deduplication", expanded=False):
        dedup_enabled = st.checkbox("Enable deduplication", value=True)
        hamming_threshold = st.slider("Similarity threshold", 0, 20, 5,
                                       help="Higher = more tolerant before calling it a duplicate")
        blur_check = st.checkbox("Drop blurry frames", value=True)
        blur_threshold = st.slider("Blur threshold", 0.0, 200.0, 60.0)
        blank_check = st.checkbox("Drop blank frames", value=True)
        blank_std_threshold = st.slider("Blank threshold", 0.0, 30.0, 8.0)

    with st.expander("📝  Transcription", expanded=True):
        engine_label = st.radio(
            "Source", ["Local Whisper", "OpenAI Whisper API", "I have a transcript file"],
        )
        local_model = local_device = None
        api_key = None
        uploaded_transcript = None
        local_compute_type = "auto"
        if engine_label == "Local Whisper":
            engine = "local"
            local_model = st.selectbox(
                "Model size",
                ["tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo", "distil-large-v3"],
                index=5,
                help="Bigger = more accurate but slower & more RAM/VRAM. large-v3 is the most "
                     "accurate; large-v3-turbo is nearly as good and noticeably faster; "
                     "distil-large-v3 trades a little accuracy for ~6x the speed of large-v3.",
            )
            st.caption("💡 Rough memory needs: tiny/base/small ~1-2GB · medium ~5GB · "
                       "large-*/turbo ~6-10GB (less with int8 below). First use downloads the "
                       "model (up to ~3GB) and caches it.")
            local_device = st.selectbox("Device", ["auto", "cpu", "cuda"], index=0)
            local_compute_type = st.selectbox(
                "Precision", ["auto", "int8", "float16", "float32"], index=0,
                help="int8 = smallest/fastest (slight accuracy loss), good for CPU or limited VRAM")
        elif engine_label == "OpenAI Whisper API":
            engine = "api"
            api_key = st.text_input("OpenAI API key", type="password",
                                     help="Or set OPENAI_API_KEY env var")
        else:
            engine = "external"
            uploaded_transcript = st.file_uploader(
                "Transcript file", type=["srt", "vtt", "json", "txt"],
                help="Timestamped (.srt/.vtt/.json/.txt) or plain paragraphs with no timestamps "
                     "(paragraphs spread evenly across the video's actual duration)."
            )
        language = st.text_input("Language hint", value="en", help="Blank = auto-detect")

    with st.expander("✨  Overall summary & key points", expanded=True):
        summarize_enabled = st.checkbox("Generate summary + key points", value=True)
        summary_method = st.selectbox(
            "Method", ["auto", "local", "openai", "ollama"], index=0,
            help="auto = OpenAI if a key is available, else local. ollama = a local LLM via "
                 "Ollama -- no API key or internet, genuinely writes a summary instead of just "
                 "picking existing sentences.")
        summary_ollama_model, summary_ollama_host = "qwen2.5:3b", "http://localhost:11434"
        if summary_method == "ollama":
            summary_ollama_model, summary_ollama_host = _ollama_picker("summary")
        max_summary_sentences = st.slider("Summary length (sentences)", 2, 10, 5)
        max_key_points = st.slider("Number of key points", 3, 15, 8)

    with st.expander("📤  Output formats", expanded=False):
        gen_docx = st.checkbox("Generate Word document", value=True)
        gen_pptx = st.checkbox("Generate PowerPoint deck", value=True)
        image_width_inches = st.slider("Word doc image width (in)", 3.0, 8.0, 6.0)

    with st.expander("🧩  Semantic sections & audio notes", expanded=True):
        chunking_enabled = st.checkbox(
            "Group frames into topical sections", value=True,
            help="Instead of one entry per raw frame, groups topically-similar consecutive "
                 "frames into one section, each with a representative image (or two), a short "
                 "audio clip, and its transcript. Turn off for the classic one-entry-per-frame report."
        )
        similarity_threshold = st.slider(
            "Topic similarity threshold", 0.0, 0.6, 0.15,
            help="Lower = merges more aggressively into fewer, larger sections")
        max_chunk_seconds = st.slider("Max section length (seconds)", 10, 180, 60)
        max_frames_per_chunk = st.slider("Max frames folded into one section", 2, 8, 4)
        generate_audio_notes = st.checkbox("Attach audio note clips", value=True)

        st.markdown('<div class="v2d-caption" style="margin-top:0.5rem;"><b>Takeaway summaries</b> '
                    '— combines several sections together before summarizing, so there\'s enough '
                    'transcript to actually distill (not just restate).</div>', unsafe_allow_html=True)
        summary_group_size = st.slider("Sections combined per takeaway summary", 2, 15, 6)
        max_summary_group_seconds = st.slider("...or max seconds per group", 30, 400, 180)
        group_summary_method = st.selectbox(
            "Takeaway summary method", ["local", "auto", "openai", "ollama"], index=0,
            help="local = fast/free, extractive (picks existing sentences). openai/auto genuinely "
                 "writes action items & takeaways via a hosted API. ollama = the same, via a local "
                 "LLM -- no API key or internet, but slower per group than local.")
        group_ollama_model, group_ollama_host = "qwen2.5:3b", "http://localhost:11434"
        if group_summary_method == "ollama":
            group_ollama_model, group_ollama_host = _ollama_picker("group")

# ============================================================================
# STAGE: SETUP & RUN
# ============================================================================
if st.session_state.stage == "setup":
    with st.expander("📂 Reopen a project to regenerate its reports", expanded=False):
        st.caption("Pick a previous `output/<name>/` folder — its Word/PowerPoint files are "
                   "rebuilt from the saved `notes.json` (no re-extraction, no re-transcription).")
        existing_projects = sorted(
            (p for p in BASE_OUT.iterdir() if p.is_dir() and (p / "notes.json").exists()),
            key=lambda p: (p / "notes.json").stat().st_mtime, reverse=True,
        ) if BASE_OUT.exists() else []

        picked_path = None
        if existing_projects:
            picked_name = st.selectbox(
                "Existing projects", [p.name for p in existing_projects],
                label_visibility="collapsed", key="reopen_project_select")
            picked_path = next(p for p in existing_projects if p.name == picked_name)
        else:
            st.caption("No previous projects with a `notes.json` found under `output/` yet.")

        custom_folder = st.text_input(
            "...or paste any project folder path (must contain notes.json)", key="reopen_custom_folder")

        if st.button("📂 Open", key="reopen_open_btn"):
            folder = Path(custom_folder).expanduser().resolve() if custom_folder.strip() else picked_path
            if folder is None:
                st.error("Pick a project above, or paste a folder path.")
            elif not (folder / "notes.json").exists():
                st.error(f"No notes.json found in {folder}")
            else:
                st.session_state.reopened_project = {
                    "project_dir": folder, "notes": Notes.load(folder / "notes.json"),
                }
                st.rerun()

    reopened = st.session_state.get("reopened_project")
    if reopened:
        r_notes, r_dir = reopened["notes"], reopened["project_dir"]
        st.markdown('<div class="v2d-card">', unsafe_allow_html=True)
        col_a, col_b = st.columns([5, 1])
        with col_a:
            st.markdown(f"**📂 {r_notes.title}**")
            st.caption(f"`{r_dir}`")
            kind = "audio-only" if r_notes.audio_only else f"{len(r_notes.sections)} section(s)"
            st.caption(f"{kind} · {len(r_notes.transcript)} transcript segments")
        with col_b:
            if st.button("✕ Close", use_container_width=True, key="reopen_close_btn"):
                del st.session_state.reopened_project
                st.rerun()

        r_summary = st.text_area("Summary", value=r_notes.summary, height=100, key="reopen_summary")
        r_key_points = st.text_area(
            "Key points (one per line)", value="\n".join(r_notes.key_points),
            height=110, key="reopen_key_points")
        rc1, rc2 = st.columns(2)
        r_gen_docx = rc1.checkbox("Word document", value=True, key="reopen_gen_docx")
        r_gen_pptx = rc2.checkbox("PowerPoint deck", value=True, key="reopen_gen_pptx")

        if st.button("🔁 Regenerate reports", type="primary", use_container_width=True, key="reopen_regen_btn"):
            r_notes.summary = r_summary
            r_notes.key_points = [ln.strip() for ln in r_key_points.splitlines() if ln.strip()]
            formats = tuple(f for f, on in (("docx", r_gen_docx), ("pptx", r_gen_pptx)) if on)
            if not formats:
                st.error("Pick at least one output format.")
            else:
                try:
                    cfg = PipelineConfig(**r_notes.config) if r_notes.config else PipelineConfig()
                except Exception:
                    cfg = PipelineConfig()
                ctx = RunContext(project_dir=r_dir, config=cfg, title=r_notes.title)
                with st.spinner("Regenerating documents from the saved notes..."):
                    outputs = render_documents(r_notes, ctx, formats=formats)
                    r_notes.save(r_dir / "notes.json")
                st.success("Regenerated.")
                dl_cols = st.columns(len(outputs))
                for col, (fmt, path) in zip(dl_cols, outputs.items()):
                    with col:
                        st.download_button(
                            f"⬇ Download {fmt.upper()}", data=path.read_bytes(), file_name=path.name,
                            use_container_width=True, key=f"reopen_dl_{fmt}",
                        )
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="v2d-sectiontitle">📁 Input</div>', unsafe_allow_html=True)

    with st.container(border=True):
        source_type_label = st.radio(
            "Where is your video?",
            ["Upload a file", "YouTube URL", "Local file path", "Google Drive link", "Zoho WorkDrive link",
             "Upload audio only (mp3/wav/etc.)"],
            horizontal=True,
            label_visibility="collapsed",
        )

        uploaded_video = None
        video_source_value = ""
        resolved_source_type = "local"

        if source_type_label == "Upload a file":
            uploaded_video = st.file_uploader(
                "Upload a video file", type=["mp4", "mov", "mkv", "avi", "webm"],
                help="Supports files up to ~2GB.")
            resolved_source_type = "local"
        elif source_type_label == "Upload audio only (mp3/wav/etc.)":
            uploaded_video = st.file_uploader(
                "Upload an audio file", type=["mp3", "wav", "m4a", "flac", "ogg", "aac", "wma", "opus"],
                help="No video/frames -- just a transcript + summary document. Supports files up to ~2GB.")
            resolved_source_type = "local"
            st.caption("🎧 Audio-only mode: frame extraction & dedup are skipped. "
                       "You'll get a transcript + summary Word doc and PowerPoint deck.")
        elif source_type_label == "YouTube URL":
            video_source_value = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
            resolved_source_type = "youtube"
        elif source_type_label == "Local file path":
            video_source_value = st.text_input("Path to video file on this machine")
            resolved_source_type = "local"
        elif source_type_label == "Google Drive link":
            video_source_value = st.text_input("Google Drive share link")
            resolved_source_type = "gdrive"
        else:
            video_source_value = st.text_input("Zoho WorkDrive share link")
            st.caption("⚠️ Best-effort only. If it fails, download manually and use 'Local file path'.")
            resolved_source_type = "zoho"

        video_quality = st.selectbox("Max download quality (YouTube only)", ["1080p", "720p", "480p", "best"], index=0)

    st.write("")
    run_clicked = st.button("▶  Run extraction, transcription & summary", type="primary", use_container_width=True)

    if run_clicked:
        try:
            with st.status("Running pipeline...", expanded=True) as status:
                status.write("Resolving video source...")
                downloads_dir = ensure_dir(BASE_OUT / "_downloads")

                if resolved_source_type == "local" and uploaded_video is not None:
                    ensure_dir(UPLOADS_DIR)
                    video_path = UPLOADS_DIR / uploaded_video.name
                    uploaded_video.seek(0)
                    with open(video_path, "wb") as f:
                        shutil.copyfileobj(uploaded_video, f, length=16 * 1024 * 1024)
                elif resolved_source_type == "local" and video_source_value:
                    video_path = resolve_source("local", video_source_value, downloads_dir, video_quality)
                elif resolved_source_type in ("youtube", "gdrive", "zoho"):
                    if not video_source_value:
                        st.error("Please provide a URL/link.")
                        st.stop()
                    video_path = resolve_source(resolved_source_type, video_source_value, downloads_dir, video_quality)
                else:
                    st.error("Please provide a video (upload a file or enter a path/URL).")
                    st.stop()

                status.write(f"✅ Video ready: `{video_path.name}`")
                video_title = slugify(video_path.stem)
                project_dir = ensure_dir(BASE_OUT / video_title)
                audio_only = is_audio_file(video_path)

                kept_frames = []
                if audio_only:
                    status.write("🎧 Audio-only input detected — skipping frame extraction & dedup.")
                else:
                    status.write("Extracting frames...")
                    raw_frames_dir = ensure_dir(project_dir / "frames_raw")
                    raw_frames = extract_frames(
                        video_path=video_path, output_dir=raw_frames_dir, mode=frame_mode,
                        interval_seconds=interval_seconds, scene_threshold=scene_threshold,
                        image_format=image_format, jpg_quality=jpg_quality,
                    )
                    status.write(f"✅ Extracted {len(raw_frames)} raw frames")

                    status.write("Deduplicating frames...")
                    dedup_frames_dir = ensure_dir(project_dir / "frames_deduped")
                    kept_frames = deduplicate_frames(
                        frame_paths=raw_frames, dedup_dir=dedup_frames_dir, enabled=dedup_enabled,
                        hamming_threshold=hamming_threshold, blur_check=blur_check,
                        blur_threshold=blur_threshold, blank_check=blank_check,
                        blank_std_threshold=blank_std_threshold,
                    )
                    status.write(f"✅ Kept {len(kept_frames)} frames after dedup")

                status.write("Getting transcript...")
                if engine == "external":
                    if uploaded_transcript is None:
                        st.error("Please upload a transcript file.")
                        st.stop()
                    ext_dir = ensure_dir(project_dir / "external_transcript_upload")
                    ext_path = ext_dir / uploaded_transcript.name
                    with open(ext_path, "wb") as f:
                        f.write(uploaded_transcript.getbuffer())
                    try:
                        duration = get_media_duration(video_path)
                    except Exception:
                        duration = None
                    segments = parse_external_transcript(ext_path, media_duration=duration)
                else:
                    if engine == "api" and api_key:
                        os.environ["OPENAI_API_KEY"] = api_key
                    audio_path = extract_audio_track(video_path, project_dir / "audio.wav")
                    segments = transcribe(
                        audio_path, engine=engine,
                        local_model=local_model, local_device=local_device,
                        local_compute_type=local_compute_type, api_key_env="OPENAI_API_KEY",
                        api_model="whisper-1", language=language,
                    )
                transcript_dir = ensure_dir(project_dir / "transcript")
                merged_segments = merge_into_sentences(segments)
                transcript_paths = write_transcript_files(merged_segments, transcript_dir, base_name="transcript")
                status.write(f"✅ Got {len(segments)} transcript segments ({len(merged_segments)} sentences)")

                summary, key_points = "", []
                if summarize_enabled:
                    status.write("Generating summary & key points...")
                    if engine == "api" and api_key:
                        os.environ["OPENAI_API_KEY"] = api_key
                    result = get_summarizer(
                        summary_method, api_key_env="OPENAI_API_KEY", openai_model="gpt-4o-mini",
                        ollama_model=summary_ollama_model, ollama_host=summary_ollama_host,
                    ).summarize(
                        full_text(merged_segments), style="narrative",
                        max_summary_sentences=max_summary_sentences, max_key_points=max_key_points,
                    )
                    summary, key_points = result["summary"], result["key_points"]
                    status.write("✅ Summary ready")

                status.update(label="Extraction complete — review below", state="complete", expanded=False)

            st.session_state.data = {
                "video_title": video_title,
                "project_dir": project_dir,
                "video_path": video_path,
                "audio_only": audio_only,
                "kept_frames": kept_frames,
                "segments": merged_segments,
                "summary": summary,
                "key_points": key_points,
                "transcript_paths": transcript_paths,
                "frame_text_map": frame_text_map(kept_frames, merged_segments) if not audio_only else {},
                "included_frames": {f.name: True for f in kept_frames},
                "full_transcript_text": "\n".join(
                    f"[{seconds_to_hhmmss(seg['start'])}] {seg['text']}" for seg in merged_segments
                ) if audio_only else "",
            }
            st.session_state.pop("reopened_project", None)
            st.session_state.stage = "review"
            st.rerun()

        except Exception as e:
            st.error(f"Pipeline failed: {e}")
            st.exception(e)

# ============================================================================
# STAGE: REVIEW & EDIT
# ============================================================================
elif st.session_state.stage == "review":
    d = st.session_state.data

    col_title, col_action = st.columns([4, 1])
    with col_title:
        st.markdown(f'<div class="v2d-sectiontitle">🔍 Review — {d["video_title"]}</div>', unsafe_allow_html=True)
    with col_action:
        if st.button("↺ Start over", use_container_width=True):
            st.session_state.stage = "setup"
            st.session_state.data = {}
            st.rerun()

    st.markdown('<div class="v2d-card">', unsafe_allow_html=True)
    st.markdown("**Overall summary**")
    st.text_area("Summary", value=d["summary"], height=110,
                 label_visibility="collapsed", key="edit_summary")
    st.markdown("**Overall key points** (one per line)")
    st.text_area(
        "Key points", value="\n".join(d["key_points"]), height=130,
        label_visibility="collapsed", key="edit_key_points",
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if d["audio_only"]:
        st.markdown('<div class="v2d-sectiontitle">📝 Full transcript</div>', unsafe_allow_html=True)
        st.caption("Edit freely — this is exactly what goes into the final documents.")
        st.text_area(
            "Full transcript", value=d["full_transcript_text"], height=400,
            label_visibility="collapsed", key="edit_full_transcript",
        )
    else:
        st.markdown(f'<div class="v2d-sectiontitle">🖼️ Frames <span class="v2d-pill">{len(d["kept_frames"])}</span></div>',
                    unsafe_allow_html=True)
        st.caption("Uncheck any frame you don't want in the final documents, and edit its paired "
                   "transcript text if needed.")
        if chunking_enabled:
            st.info("🧩 Semantic sections mode is on: frames will be grouped into topical sections with "
                    "takeaway summaries at export time. Include/exclude checkboxes below are respected, "
                    "but per-frame text edits are not (each section's transcript is regenerated fresh "
                    "from the source transcript). Turn off grouping in the sidebar to use per-frame "
                    "text edits directly.", icon="🧩")

        for frame_path in d["kept_frames"]:
            with st.container(border=True):
                cols = st.columns([1, 2])
                with cols[0]:
                    st.checkbox(
                        frame_path.stem.replace("frame_", "⏱ "),
                        value=d["included_frames"].get(frame_path.name, True),
                        key=f"include_{frame_path.name}",
                    )
                    st.image(str(frame_path), use_container_width=True)
                with cols[1]:
                    st.text_area(
                        "Transcript for this frame",
                        value=d["frame_text_map"].get(frame_path.name, ""),
                        height=220,
                        key=f"text_{frame_path.name}",
                    )

    st.write("")
    generate_clicked = st.button("▶  Generate Word & PowerPoint documents", type="primary", use_container_width=True)

    if generate_clicked:
        final_summary = st.session_state.get("edit_summary", d["summary"])
        final_key_points = [l.strip() for l in st.session_state.get("edit_key_points", "").splitlines() if l.strip()]

        with st.spinner("Building documents..."):
            outputs = {}
            docx_path = d["project_dir"] / "video_report.docx"
            pptx_path = d["project_dir"] / "video_report.pptx"

            if d["audio_only"]:
                final_transcript_text = st.session_state.get("edit_full_transcript", d["full_transcript_text"])
                if gen_docx:
                    build_audio_docx(
                        d["segments"], d["video_title"], docx_path,
                        summary=final_summary, key_points=final_key_points,
                        transcript_text_override=final_transcript_text,
                    )
                    outputs["docx_path"] = docx_path
                if gen_pptx:
                    build_audio_pptx(
                        d["segments"], d["video_title"], pptx_path,
                        summary=final_summary, key_points=final_key_points,
                        transcript_text_override=final_transcript_text,
                    )
                    outputs["pptx_path"] = pptx_path
                included = []
            else:
                included = [f for f in d["kept_frames"] if st.session_state.get(f"include_{f.name}", True)]

                if chunking_enabled and included:
                    sections = compute_sections(
                        included, d["segments"], similarity_threshold=similarity_threshold,
                        max_chunk_seconds=max_chunk_seconds, max_frames_per_chunk=max_frames_per_chunk,
                    )
                    audio_notes_dir = ensure_dir(d["project_dir"] / "audio_notes") if generate_audio_notes else None
                    for section in sections:
                        section["images"] = representative_images(section)
                        section["transcript_text"] = " ".join(
                            s["text"].strip() for s in section["segments"]).strip()
                        section["audio_clip"] = (
                            extract_audio_clip(d["video_path"], section["start"], section["end"], audio_notes_dir)
                            if audio_notes_dir else None
                        )

                    groups = group_sections_for_summary(
                        sections, group_size=summary_group_size, max_group_seconds=max_summary_group_seconds,
                    )
                    group_summarizer = get_summarizer(
                        group_summary_method, api_key_env="OPENAI_API_KEY", openai_model="gpt-4o-mini",
                        ollama_model=group_ollama_model, ollama_host=group_ollama_host)
                    for group in groups:
                        cr = summarize_group(
                            group, group_summarizer, style="action_items",
                            max_summary_sentences=3, max_key_points=6,
                        )
                        group["summary"], group["key_points"] = cr["summary"], cr["key_points"]

                    # The overall summary was generated back at "Run" time, from the
                    # full raw transcript, before sections existed. Now that the
                    # (already condensed) group takeaway summaries are available,
                    # upgrade to those as the input instead -- a few KB of clean
                    # text beats tens of thousands of characters of raw transcript,
                    # which is exactly where small/local models tend to drift into
                    # markdown formatting or invented-sounding filler. Only when the
                    # user hasn't hand-edited the summary/key points during review --
                    # an edit is respected as-is.
                    if summarize_enabled and final_summary == d["summary"] and final_key_points == d["key_points"]:
                        # Each key point on its own line, not one labeled blob --
                        # keeps the local extractive summarizer's sentence
                        # splitter from picking a whole annotated line verbatim.
                        group_text = "\n\n".join(
                            "\n".join([g["summary"], *g["key_points"]]).strip()
                            for g in groups if g.get("summary") or g.get("key_points")
                        )
                        if group_text.strip():
                            overall_summarizer = get_summarizer(
                                summary_method, api_key_env="OPENAI_API_KEY", openai_model="gpt-4o-mini",
                                ollama_model=summary_ollama_model, ollama_host=summary_ollama_host)
                            cr = overall_summarizer.summarize(
                                group_text, style="narrative",
                                max_summary_sentences=max_summary_sentences, max_key_points=max_key_points)
                            final_summary = cr["summary"] or final_summary
                            final_key_points = cr["key_points"] or final_key_points

                    if gen_docx:
                        build_sections_docx(
                            groups, d["video_title"], docx_path,
                            overall_summary=final_summary, overall_key_points=final_key_points,
                            image_width_inches=image_width_inches,
                        )
                        outputs["docx_path"] = docx_path
                    if gen_pptx:
                        build_sections_pptx(
                            groups, d["video_title"], pptx_path,
                            overall_summary=final_summary, overall_key_points=final_key_points,
                        )
                        outputs["pptx_path"] = pptx_path
                else:
                    text_overrides = {f.name: st.session_state.get(f"text_{f.name}", "") for f in d["kept_frames"]}
                    if gen_docx:
                        build_frames_docx(
                            included, d["segments"], d["video_title"], docx_path,
                            image_width_inches=image_width_inches, summary=final_summary,
                            key_points=final_key_points, text_overrides=text_overrides,
                        )
                        outputs["docx_path"] = docx_path
                    if gen_pptx:
                        build_frames_pptx(
                            included, d["segments"], d["video_title"], pptx_path,
                            summary=final_summary, key_points=final_key_points, text_overrides=text_overrides,
                        )
                        outputs["pptx_path"] = pptx_path

        try:
            notes_obj = Notes(
                title=d["video_title"], source={"kind": "streamlit"}, audio_only=d["audio_only"],
                summary=final_summary, key_points=final_key_points,
                transcript=[Segment(**s) for s in d["segments"]],
                config={"render": {"image_width_inches": image_width_inches}},
            )
            if not d["audio_only"] and chunking_enabled and included:
                for group in groups:
                    section_ids = []
                    for section in group["sections"]:
                        sid = f"s{len(notes_obj.sections) + 1:03d}"
                        notes_obj.sections.append(Section(
                            id=sid, start=section["start"], end=section["end"],
                            representative=[Path(img).name for img in section.get("images", [])],
                            transcript_text=section.get("transcript_text", ""),
                            audio_clip=Path(section["audio_clip"]).name if section.get("audio_clip") else None,
                        ))
                        section_ids.append(sid)
                    notes_obj.groups.append(Group(
                        start=group["start"], end=group["end"], section_ids=section_ids,
                        summary=group.get("summary", ""), key_points=group.get("key_points", []),
                    ))
            notes_obj.save(d["project_dir"] / "notes.json")
        except Exception as e:
            st.warning(f"Documents were generated, but notes.json could not be saved ({e}) — "
                       "reopening this project later to regenerate won't be available.")

        d["final_summary"] = final_summary
        d["final_key_points"] = final_key_points
        d["included_frame_paths"] = included
        d.update(outputs)
        st.session_state.stage = "done"
        st.rerun()

# ============================================================================
# STAGE: DONE
# ============================================================================
elif st.session_state.stage == "done":
    d = st.session_state.data

    col_title, col_action = st.columns([4, 1])
    with col_title:
        st.markdown(f'<div class="v2d-sectiontitle">✅ Ready — {d["video_title"]}</div>', unsafe_allow_html=True)
    with col_action:
        if st.button("↺ New video", use_container_width=True):
            st.session_state.stage = "setup"
            st.session_state.data = {}
            st.rerun()

    dl_cols = st.columns(2)
    if "docx_path" in d:
        with dl_cols[0]:
            with open(d["docx_path"], "rb") as f:
                st.download_button(
                    "⬇  Download Word document (.docx)", data=f.read(), file_name=d["docx_path"].name,
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    type="primary", use_container_width=True,
                )
    if "pptx_path" in d:
        with dl_cols[1]:
            with open(d["pptx_path"], "rb") as f:
                st.download_button(
                    "⬇  Download PowerPoint deck (.pptx)", data=f.read(), file_name=d["pptx_path"].name,
                    mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                    type="primary", use_container_width=True,
                )

    tdl_cols = st.columns(3)
    for col, fmt in zip(tdl_cols, ["json", "txt", "srt"]):
        p = d["transcript_paths"][fmt]
        with col:
            st.download_button(f"⬇ Transcript (.{fmt})", data=p.read_bytes(),
                                file_name=p.name, use_container_width=True)

    st.write("")
    if d.get("final_summary"):
        st.markdown('<div class="v2d-card">', unsafe_allow_html=True)
        st.markdown("**Summary**")
        st.write(d["final_summary"])
        if d.get("final_key_points"):
            st.markdown("**Key points**")
            for kp in d["final_key_points"]:
                st.markdown(f"- {kp}")
        st.markdown('</div>', unsafe_allow_html=True)

    if not d.get("audio_only"):
        st.markdown(f'<div class="v2d-sectiontitle">🖼️ Frames used '
                    f'<span class="v2d-pill">{len(d.get("included_frame_paths", []))}</span></div>',
                    unsafe_allow_html=True)
        cols = st.columns(4)
        for i, frame_path in enumerate(d.get("included_frame_paths", [])):
            with cols[i % 4]:
                st.image(str(frame_path), caption=frame_path.stem.replace("frame_", ""), use_container_width=True)
