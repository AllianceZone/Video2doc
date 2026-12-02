#!/usr/bin/env python3
"""
Streamlit UI for video2doc.

Run with:
    streamlit run app.py

Workflow: pick a source and the main options in the page (fine-tuning knobs
live in the sidebar) -> run the full pipeline (extraction, transcription,
sectioning, summarization) -> download Word/PowerPoint. A thin wrapper around
v2d_core.pipeline.run_pipeline + render_documents, same as main.py -- the only
Streamlit-specific bits are resolving an upload to a local path first and
turning widgets into a PipelineConfig.

Look and feel come from the theme in .streamlit/config.toml and native
Streamlit elements (bordered containers, Material icons, badges) -- no injected
CSS. Script order matters: the sidebar's widgets are defined before the main
area so their values exist when the Run handler builds the PipelineConfig.
"""

import os
import shutil
from pathlib import Path

import streamlit as st

from v2d_core.config import PipelineConfig
from v2d_core.log import configure_logging
from v2d_core.pipeline import RunContext, render_documents, run_pipeline
from v2d_core.source import resolve_source
from v2d_core.summarize import DEFAULT_CLAUDE_MODEL, list_ollama_models, ollama_available
from v2d_core.timecode import slugify
from v2d_core.types import Notes

# Offered when a summary method is "claude". Opus is the most capable; Sonnet
# and Haiku trade some quality for lower cost and latency.
CLAUDE_MODELS = [DEFAULT_CLAUDE_MODEL, "claude-sonnet-5-5", "claude-haiku-5-5"]

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo", "distil-large-v3"]

SUMMARY_METHOD_LABELS = {
    "auto": "Auto (best available)",
    "local": "Local · free, extractive",
    "openai": "OpenAI",
    "claude": "Claude (Anthropic)",
    "ollama": "Ollama · local LLM",
}

SOURCE_KINDS = {
    "upload": ":material/upload: Upload",
    "link": ":material/link: Link",
    "path": ":material/folder_open: Local path",
}
UPLOAD_KINDS = {"video": ":material/videocam: Video", "audio": ":material/headphones: Audio only"}
LINK_SERVICES = {"youtube": "YouTube", "gdrive": "Google Drive", "zoho": "Zoho WorkDrive"}
TRANSCRIPT_SOURCES = {
    "local": ":material/memory: Local Whisper",
    "api": ":material/cloud: OpenAI Whisper API",
    "external": ":material/upload_file: Transcript file",
}

NEW_TAB = ":material/add_circle: New report"
REOPEN_TAB = ":material/history: Reopen a project"

_STAGE_LABELS = {
    "resolve_source": "Resolving source",
    "extract_frames": "Extracting frames",
    "dedup": "Deduplicating frames",
    "transcribe": "Transcribing",
    "sections": "Grouping into sections & generating takeaways",
    "summarize": "Generating overall summary",
    "pipeline": "Finishing up",
}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _ollama_picker(key_prefix: str, default_model: str = "qwen2.5:3b"):
    """Host + model widgets for a summarizer set to 'ollama', with a live
    reachability check so the user isn't left guessing why it fell back to the
    local summarizer. Returns (model, host)."""
    host = st.text_input("Ollama host", value="http://localhost:11434", key=f"{key_prefix}_ollama_host",
                         persist_state="page")
    if ollama_available(host):
        models = list_ollama_models(host)
        st.caption(":material/check_circle: Ollama detected"
                   + (f" · {len(models)} model(s) pulled" if models else ""))
    else:
        models = []
        st.caption(
            ":material/warning: Ollama not detected at this host — install from https://ollama.com, "
            f"run it, then `ollama pull {default_model}`. Falls back to the local extractive "
            "summarizer if unreachable."
        )
    if models:
        default_idx = models.index(default_model) if default_model in models else 0
        model = st.selectbox("Ollama model", models, index=default_idx, key=f"{key_prefix}_ollama_model",
                             persist_state="page")
    else:
        model = st.text_input("Ollama model", value=default_model, key=f"{key_prefix}_ollama_model_txt",
                              persist_state="page")
    return model, host


def _open_project(picked_path):
    """'Open' button callback. Runs before the rerun, so it can also keep the
    Reopen tab selected (a widget's state can't be set once it's drawn)."""
    st.session_state.mode_tab = REOPEN_TAB
    custom_folder = st.session_state.get("reopen_custom_folder", "")
    folder = Path(custom_folder).expanduser().resolve() if custom_folder.strip() else picked_path
    if folder is None:
        st.session_state.reopen_error = "Pick a project above, or paste a folder path."
    elif not (folder / "notes.json").exists():
        st.session_state.reopen_error = f"No notes.json found in {folder}"
    else:
        st.session_state.pop("reopen_error", None)
        st.session_state.reopened_project = {
            "project_dir": folder, "notes": Notes.load(folder / "notes.json"),
        }


def _close_project():
    st.session_state.mode_tab = REOPEN_TAB
    st.session_state.pop("reopened_project", None)


st.set_page_config(page_title="video2doc", page_icon=":material/movie:", layout="centered")
configure_logging("INFO")

if "stage" not in st.session_state:
    st.session_state.stage = "setup"       # setup -> done
if "data" not in st.session_state:
    st.session_state.data = {}

BASE_OUT = ensure_dir(Path("output"))
UPLOADS_DIR = ensure_dir(Path("_ui_uploads"))

# ============================================================================
# HEADER
# ============================================================================
st.title(":material/movie: video2doc", anchor=False)
st.caption("Turn a video or audio recording into a polished Word document and PowerPoint deck — "
           "topical sections, audio notes, the full transcript, and AI-written summaries.")
with st.container(horizontal=True, gap="small"):
    st.badge("Smart frame grouping", icon=":material/photo_library:", color="green")
    st.badge("Audio notes", icon=":material/graphic_eq:", color="blue")
    st.badge("AI summaries", icon=":material/auto_awesome:", color="violet")
    st.badge("Video or audio-only", icon=":material/headphones:", color="orange")
st.space("small")

# ============================================================================
# SIDEBAR — fine-tuning knobs (rendered on every stage, so values survive a
# "New video" round trip)
# ============================================================================
with st.sidebar:
    st.subheader(":material/tune: Fine-tuning", anchor=False)
    st.caption("Optional — the defaults work well for most recordings.")

    with st.expander("Frame extraction", icon=":material/photo_library:"):
        frame_mode = st.selectbox("Mode", ["hybrid", "fixed", "scene"], index=0, key="frame_mode",
                                  help="hybrid = fixed interval + scene-change detection")
        interval_seconds = st.number_input("Interval (seconds)", min_value=1, max_value=120, value=5,
                                           key="interval_seconds")
        scene_threshold = st.slider("Scene sensitivity", 10.0, 50.0, 27.0, key="scene_threshold",
                                    help="Lower = more scene changes detected")
        image_format = st.segmented_control("Image format", ["jpg", "png"], default="jpg", required=True,
                                            key="image_format")
        jpg_quality = st.slider("JPEG quality", 50, 100, 95, key="jpg_quality",
                                disabled=image_format != "jpg")

    with st.expander("Duplicate & low-quality frames", icon=":material/filter_alt:"):
        dedup_enabled = st.toggle("Remove near-duplicate frames", value=True, key="dedup_enabled")
        hamming_threshold = st.slider("Similarity threshold", 0, 20, 5, key="hamming_threshold",
                                      disabled=not dedup_enabled,
                                      help="Higher = more tolerant before calling it a duplicate")
        blur_check = st.toggle("Drop blurry frames", value=True, key="blur_check")
        blur_threshold = st.slider("Blur threshold", 0.0, 200.0, 60.0, key="blur_threshold",
                                   disabled=not blur_check)
        blank_check = st.toggle("Drop blank frames", value=True, key="blank_check")
        blank_std_threshold = st.slider("Blank threshold", 0.0, 30.0, 8.0, key="blank_std_threshold",
                                        disabled=not blank_check)

    with st.expander("Topical sections", icon=":material/view_agenda:"):
        similarity_threshold = st.slider(
            "Topic similarity threshold", 0.0, 0.6, 0.15, key="similarity_threshold",
            help="Lower = merges more aggressively into fewer, larger sections")
        max_chunk_seconds = st.slider("Max section length (seconds)", 10, 180, 60, key="max_chunk_seconds")
        max_frames_per_chunk = st.slider("Max frames folded into one section", 2, 8, 4,
                                         key="max_frames_per_chunk")

    with st.expander("Summary length & grouping", icon=":material/short_text:"):
        max_summary_sentences = st.slider("Summary length (sentences)", 2, 10, 5, key="max_summary_sentences")
        max_key_points = st.slider("Number of key points", 3, 15, 8, key="max_key_points")
        st.caption("Takeaway summaries combine several sections before summarizing, so there's enough "
                   "transcript to actually distill (not just restate).")
        summary_group_size = st.slider("Sections combined per takeaway summary", 2, 15, 6,
                                       key="summary_group_size")
        max_summary_group_seconds = st.slider("...or max seconds per group", 30, 400, 180,
                                              key="max_summary_group_seconds")

    with st.expander("Word document", icon=":material/article:"):
        image_width_inches = st.slider("Image width (inches)", 3.0, 8.0, 6.0, key="image_width_inches")

# ============================================================================
# STAGE: SETUP & RUN
# ============================================================================
if st.session_state.stage == "setup":
    # Keyed + on_change="rerun" so the selected tab is tracked in session state
    # (the Open/Close callbacks set it). Both tabs still render every run, so
    # no widget state is dropped by switching between them.
    new_tab, reopen_tab = st.tabs([NEW_TAB, REOPEN_TAB], key="mode_tab", on_change="rerun")

    # ------------------------------------------------------------------ new
    with new_tab:
        # ---- 1. Source ---------------------------------------------------
        with st.container(border=True):
            st.subheader(":material/video_library: Source", anchor=False)
            source_kind = st.segmented_control(
                "Where is your recording?", list(SOURCE_KINDS), format_func=SOURCE_KINDS.get,
                default="upload", required=True, key="source_kind", label_visibility="collapsed")

            uploaded_video = None
            video_source_value = ""
            resolved_source_type = "local"
            video_quality = "1080p"    # only used for YouTube downloads

            if source_kind == "upload":
                upload_kind = st.segmented_control(
                    "File type", list(UPLOAD_KINDS), format_func=UPLOAD_KINDS.get,
                    default="video", required=True, key="upload_kind", label_visibility="collapsed")
                if upload_kind == "video":
                    uploaded_video = st.file_uploader(
                        "Upload a video file", type=["mp4", "mov", "mkv", "avi", "webm"],
                        help="Supports files up to ~2GB.", key="video_upload")
                else:
                    uploaded_video = st.file_uploader(
                        "Upload an audio file", type=["mp3", "wav", "m4a", "flac", "ogg", "aac", "wma", "opus"],
                        help="No video/frames -- just a transcript + summary document. Supports files up to ~2GB.",
                        key="audio_upload")
                    st.caption(":material/headphones: Audio-only mode: frame extraction & dedup are "
                               "skipped. You'll get a transcript + summary Word document and PowerPoint deck.")
            elif source_kind == "link":
                resolved_source_type = st.segmented_control(
                    "Service", list(LINK_SERVICES), format_func=LINK_SERVICES.get,
                    default="youtube", required=True, key="link_service", label_visibility="collapsed")
                if resolved_source_type == "youtube":
                    url_col, quality_col = st.columns([3, 1], vertical_alignment="bottom")
                    video_source_value = url_col.text_input(
                        "YouTube URL", placeholder="https://www.youtube.com/watch?v=...", key="youtube_url")
                    video_quality = quality_col.selectbox(
                        "Max quality", ["1080p", "720p", "480p", "best"], index=0, key="video_quality")
                elif resolved_source_type == "gdrive":
                    video_source_value = st.text_input("Google Drive share link", key="gdrive_url")
                else:
                    video_source_value = st.text_input("Zoho WorkDrive share link", key="zoho_url")
                    st.caption(":material/warning: Best-effort only. If it fails, download the file "
                               "manually and use **Local path**.")
            else:
                video_source_value = st.text_input("Path to video file on this machine", key="local_path")

        # ---- 2. Transcript -----------------------------------------------
        with st.container(border=True):
            st.subheader(":material/subtitles: Transcript", anchor=False)
            engine = st.segmented_control(
                "Transcript source", list(TRANSCRIPT_SOURCES), format_func=TRANSCRIPT_SOURCES.get,
                default="local", required=True, key="engine", label_visibility="collapsed")

            local_model = local_device = None
            api_key = None
            uploaded_transcript = None
            local_compute_type = "auto"
            if engine == "local":
                model_col, device_col, precision_col = st.columns(3)
                local_model = model_col.selectbox(
                    "Model size", WHISPER_MODELS, index=5, key="local_model",
                    help="Bigger = more accurate but slower & more RAM/VRAM. large-v3 is the most "
                         "accurate; large-v3-turbo is nearly as good and noticeably faster; "
                         "distil-large-v3 trades a little accuracy for ~6x the speed of large-v3.")
                local_device = device_col.selectbox("Device", ["auto", "cpu", "cuda"], index=0, key="local_device")
                local_compute_type = precision_col.selectbox(
                    "Precision", ["auto", "int8", "float16", "float32"], index=0, key="local_compute_type",
                    help="int8 = smallest/fastest (slight accuracy loss), good for CPU or limited VRAM")
                st.caption(":material/memory: Rough memory needs: tiny/base/small ~1-2GB · medium ~5GB · "
                           "large-*/turbo ~6-10GB (less with int8). First use downloads the model "
                           "(up to ~3GB) and caches it.")
            elif engine == "api":
                api_key = st.text_input("OpenAI API key", type="password", key="openai_api_key",
                                        help="Or set OPENAI_API_KEY env var")
            else:
                uploaded_transcript = st.file_uploader(
                    "Transcript file", type=["srt", "vtt", "json", "txt"], key="transcript_upload",
                    help="Timestamped (.srt/.vtt/.json/.txt) or plain paragraphs with no timestamps "
                         "(paragraphs spread evenly across the video's actual duration).")
            language = st.text_input("Language hint", value="en", key="language", width=220,
                                     help="Blank = auto-detect")

        # ---- 3. AI summaries ---------------------------------------------
        with st.container(border=True):
            st.subheader(":material/auto_awesome: AI summaries", anchor=False)
            summarize_enabled = st.toggle(
                "Generate summaries", value=True, key="summarize_enabled",
                help="The overall summary + key points and the per-group takeaway summaries. "
                     "Off = a report without summaries.")
            overall_col, takeaway_col = st.columns(2)
            summary_method = overall_col.selectbox(
                "Overall summary & key points", ["auto", "local", "openai", "claude", "ollama"], index=0,
                format_func=SUMMARY_METHOD_LABELS.get, key="summary_method", disabled=not summarize_enabled,
                help="Auto = Claude if an Anthropic key is set, else OpenAI if an OpenAI key is set, "
                     "else local. Claude = Anthropic's Claude API (needs an API key). Ollama = a local "
                     "LLM -- no API key or internet, genuinely writes a summary instead of just "
                     "picking existing sentences.")
            group_summary_method = takeaway_col.selectbox(
                "Takeaway summaries", ["local", "auto", "openai", "claude", "ollama"], index=0,
                format_func=SUMMARY_METHOD_LABELS.get, key="group_summary_method",
                disabled=not summarize_enabled,
                help="Local = fast/free, extractive (picks existing sentences). Claude/OpenAI/Auto "
                     "genuinely write action items & takeaways via a hosted API (one call per group). "
                     "Ollama = the same, via a local LLM -- no API key or internet, but slower per "
                     "group than local.")

            # Provider settings appear under the method that needs them. One
            # Claude model + key serves both summary levels (the pipeline has a
            # single summarization.claude_model).
            summary_ollama_model, summary_ollama_host = "qwen2.5:3b", "http://localhost:11434"
            group_ollama_model, group_ollama_host = "qwen2.5:3b", "http://localhost:11434"
            claude_model, anthropic_key = DEFAULT_CLAUDE_MODEL, ""
            if summarize_enabled and "claude" in (summary_method, group_summary_method):
                with st.container(border=True):
                    st.markdown("**:material/smart_toy: Claude (Anthropic)**")
                    model_col, key_col = st.columns(2)
                    claude_model = model_col.selectbox(
                        "Claude model", CLAUDE_MODELS, index=0, key="claude_model", persist_state="page",
                        help="Used for every summary set to Claude. Opus = best quality; Sonnet and "
                             "Haiku are cheaper and faster.")
                    anthropic_key = key_col.text_input(
                        "Anthropic API key", type="password", key="anthropic_key", persist_state="page",
                        help="From console.anthropic.com (a claude.ai chat subscription doesn't include "
                             "API access). Or set the ANTHROPIC_API_KEY env var before starting the app.")
                    if not (anthropic_key or os.environ.get("ANTHROPIC_API_KEY")):
                        st.caption(":material/warning: No Anthropic key yet — summaries will fall back "
                                   "to the local extractive summarizer until one is set.")
            if summarize_enabled and summary_method == "ollama":
                with st.container(border=True):
                    st.markdown("**:material/dns: Ollama — overall summary**")
                    summary_ollama_model, summary_ollama_host = _ollama_picker("summary")
            if summarize_enabled and group_summary_method == "ollama":
                with st.container(border=True):
                    st.markdown("**:material/dns: Ollama — takeaway summaries**")
                    group_ollama_model, group_ollama_host = _ollama_picker("group")

        # ---- 4. Report ---------------------------------------------------
        with st.container(border=True):
            st.subheader(":material/description: Report", anchor=False)
            formats_col, structure_col = st.columns(2)
            with formats_col:
                gen_docx = st.toggle("Word document", value=True, key="gen_docx")
                gen_pptx = st.toggle("PowerPoint deck", value=True, key="gen_pptx")
            with structure_col:
                chunking_enabled = st.toggle(
                    "Group frames into topical sections", value=True, key="chunking_enabled",
                    help="Instead of one entry per raw frame, groups topically-similar consecutive "
                         "frames into one section, each with a representative image (or two), a short "
                         "audio clip, and its transcript. Turn off for the classic one-entry-per-frame report.")
                generate_audio_notes = st.toggle("Attach audio note clips", value=True,
                                                 key="generate_audio_notes")

        run_clicked = st.button("Generate documents", type="primary", icon=":material/play_arrow:",
                                width="stretch", key="run_btn")

        if run_clicked:
            try:
                with st.status("Running pipeline...", expanded=True) as status:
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
                        video_path = resolve_source(resolved_source_type, video_source_value, downloads_dir,
                                                    video_quality)
                    else:
                        st.error("Please provide a video (upload a file or enter a path/URL).")
                        st.stop()

                    status.write(f":material/check: Source ready: `{video_path.name}`")
                    video_title = slugify(video_path.stem)
                    project_dir = ensure_dir(BASE_OUT / video_title)

                    external_transcript_path = None
                    if engine == "external":
                        if uploaded_transcript is None:
                            st.error("Please upload a transcript file.")
                            st.stop()
                        ext_dir = ensure_dir(project_dir / "external_transcript_upload")
                        external_transcript_path = ext_dir / uploaded_transcript.name
                        with open(external_transcript_path, "wb") as f:
                            f.write(uploaded_transcript.getbuffer())

                    if engine == "api" and api_key:
                        os.environ["OPENAI_API_KEY"] = api_key
                    if anthropic_key:
                        os.environ["ANTHROPIC_API_KEY"] = anthropic_key

                    cfg = PipelineConfig()
                    cfg.frame_extraction.mode = frame_mode
                    cfg.frame_extraction.interval_seconds = interval_seconds
                    cfg.frame_extraction.scene_threshold = scene_threshold
                    cfg.frame_extraction.image_format = image_format
                    cfg.frame_extraction.jpg_quality = jpg_quality
                    cfg.dedup.enabled = dedup_enabled
                    cfg.dedup.hamming_threshold = hamming_threshold
                    cfg.dedup.blur_check = blur_check
                    cfg.dedup.blur_threshold = blur_threshold
                    cfg.dedup.blank_check = blank_check
                    cfg.dedup.blank_std_threshold = blank_std_threshold
                    cfg.transcription.engine = engine
                    if local_model:
                        cfg.transcription.local_model = local_model
                    if local_device:
                        cfg.transcription.local_device = local_device
                    cfg.transcription.local_compute_type = local_compute_type
                    cfg.transcription.language = language
                    cfg.transcription.external_transcript_path = (
                        str(external_transcript_path) if external_transcript_path else None)
                    cfg.summarization.enabled = summarize_enabled
                    cfg.summarization.method = summary_method
                    cfg.summarization.max_summary_sentences = max_summary_sentences
                    cfg.summarization.max_key_points = max_key_points
                    cfg.summarization.ollama_model = summary_ollama_model
                    cfg.summarization.ollama_host = summary_ollama_host
                    cfg.summarization.claude_model = claude_model
                    cfg.sectioning.enabled = chunking_enabled
                    cfg.sectioning.similarity_threshold = similarity_threshold
                    cfg.sectioning.max_chunk_seconds = max_chunk_seconds
                    cfg.sectioning.max_frames_per_chunk = max_frames_per_chunk
                    cfg.sectioning.generate_audio_notes = generate_audio_notes
                    cfg.sectioning.summary_group_size = summary_group_size
                    cfg.sectioning.max_summary_group_seconds = max_summary_group_seconds
                    cfg.sectioning.group_summary_method = group_summary_method
                    cfg.render.image_width_inches = image_width_inches
                    # An interactive Run should reflect the settings just chosen, not
                    # silently reuse a previous run's intermediate output.
                    cfg.resume = False

                    def _on_event(stage, evt_status, extra, _status=status):
                        label = _STAGE_LABELS.get(stage, stage)
                        if evt_status == "running":
                            _status.write(f"{label}...")
                        elif evt_status == "done":
                            _status.write(f":material/check: {label} done")

                    ctx = RunContext(
                        project_dir=project_dir, source_type="local", source_ref=str(video_path),
                        config=cfg, title=video_title, video_quality=video_quality, on_event=_on_event,
                    )

                    notes = run_pipeline(ctx)

                    formats = tuple(f for f, on in (("docx", gen_docx), ("pptx", gen_pptx)) if on)
                    outputs = render_documents(notes, ctx, formats=formats) if formats else {}

                    status.update(label="Done", state="complete", expanded=False)

                st.session_state.data = {
                    "video_title": video_title,
                    "project_dir": project_dir,
                    "transcript_dir": ctx.transcript_dir,
                    "notes": notes,
                    **outputs,
                }
                st.session_state.pop("reopened_project", None)
                st.session_state.stage = "done"
                st.rerun()

            except Exception as e:
                st.error(f"Pipeline failed: {e}", icon=":material/error:")
                st.exception(e)

    # --------------------------------------------------------------- reopen
    with reopen_tab:
        with st.container(border=True):
            st.subheader(":material/history: Reopen a project", anchor=False)
            st.caption("Rebuild a previous run's Word/PowerPoint files from its saved `notes.json` — "
                       "no re-extraction, no re-transcription. You can edit the summary and key "
                       "points first.")
            existing_projects = sorted(
                (p for p in BASE_OUT.iterdir() if p.is_dir() and (p / "notes.json").exists()),
                key=lambda p: (p / "notes.json").stat().st_mtime, reverse=True,
            ) if BASE_OUT.exists() else []

            picked_path = None
            if existing_projects:
                picked_name = st.selectbox(
                    "Recent projects", [p.name for p in existing_projects], key="reopen_project_select")
                picked_path = next(p for p in existing_projects if p.name == picked_name)
            else:
                st.caption("No previous projects with a `notes.json` found under `output/` yet.")

            st.text_input(  # read by _open_project via session state
                "...or paste any project folder path", placeholder="A folder that contains notes.json",
                key="reopen_custom_folder")

            st.button("Open", icon=":material/folder_open:", key="reopen_open_btn",
                      on_click=_open_project, args=(picked_path,))
            if reopen_error := st.session_state.pop("reopen_error", None):
                st.error(reopen_error)

        reopened = st.session_state.get("reopened_project")
        if reopened:
            r_notes, r_dir = reopened["notes"], reopened["project_dir"]
            with st.container(border=True):
                head_col, close_col = st.columns([5, 1], vertical_alignment="center")
                with head_col:
                    st.markdown(f"**:material/folder: {r_notes.title}**")
                    kind = "audio-only" if r_notes.audio_only else f"{len(r_notes.sections)} section(s)"
                    st.caption(f"`{r_dir}` · {kind} · {len(r_notes.transcript)} transcript segments")
                close_col.button("Close", icon=":material/close:", width="stretch", key="reopen_close_btn",
                                 on_click=_close_project)

                r_summary = st.text_area("Summary", value=r_notes.summary, height=100, key="reopen_summary")
                r_key_points = st.text_area(
                    "Key points (one per line)", value="\n".join(r_notes.key_points),
                    height=110, key="reopen_key_points")
                with st.container(horizontal=True):
                    r_gen_docx = st.toggle("Word document", value=True, key="reopen_gen_docx")
                    r_gen_pptx = st.toggle("PowerPoint deck", value=True, key="reopen_gen_pptx")

                if st.button("Regenerate reports", type="primary", icon=":material/refresh:",
                             width="stretch", key="reopen_regen_btn"):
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
                        st.success("Regenerated.", icon=":material/check_circle:")
                        with st.container(horizontal=True):
                            for fmt, path in outputs.items():
                                st.download_button(
                                    f"Download {fmt.upper()}", data=path.read_bytes(), file_name=path.name,
                                    icon=":material/download:", width="stretch", key=f"reopen_dl_{fmt}",
                                )

# ============================================================================
# STAGE: DONE
# ============================================================================
elif st.session_state.stage == "done":
    d = st.session_state.data
    notes: Notes = d["notes"]

    title_col, action_col = st.columns([4, 1], vertical_alignment="center")
    with title_col:
        st.subheader(f":material/check_circle: Ready — {d['video_title']}", anchor=False)
    with action_col:
        if st.button("New video", icon=":material/restart_alt:", width="stretch", key="new_video_btn"):
            st.session_state.stage = "setup"
            st.session_state.data = {}
            st.rerun()

    with st.container(border=True):
        st.markdown("**:material/download: Documents**")
        if "docx" in d or "pptx" in d:
            with st.container(horizontal=True):
                if "docx" in d:
                    st.download_button(
                        "Word document (.docx)", data=d["docx"].read_bytes(), file_name=d["docx"].name,
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        type="primary", icon=":material/description:", width="stretch", key="dl_docx",
                    )
                if "pptx" in d:
                    st.download_button(
                        "PowerPoint deck (.pptx)", data=d["pptx"].read_bytes(), file_name=d["pptx"].name,
                        mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                        type="primary", icon=":material/slideshow:", width="stretch", key="dl_pptx",
                    )
        else:
            st.caption("No Word or PowerPoint output was selected for this run.")

        transcripts = [(fmt, d["transcript_dir"] / f"transcript.{fmt}") for fmt in ("json", "txt", "srt")]
        transcripts = [(fmt, p) for fmt, p in transcripts if p.exists()]
        if transcripts:
            st.caption("Transcript")
            with st.container(horizontal=True):
                for fmt, p in transcripts:
                    st.download_button(f".{fmt}", data=p.read_bytes(), file_name=p.name,
                                       icon=":material/download:", width="stretch", key=f"dl_transcript_{fmt}")

    frames = [] if notes.audio_only else sorted((d["project_dir"] / "frames_deduped").glob("frame_*"))
    tab_labels = [":material/summarize: Summary"]
    if not notes.audio_only:
        tab_labels.append(f":material/photo_library: Frames ({len(frames)})")
    result_tabs = st.tabs(tab_labels)

    with result_tabs[0]:
        if notes.summary:
            st.write(notes.summary)
        if notes.key_points:
            st.markdown("**Key points**")
            st.markdown("\n".join(f"- {kp}" for kp in notes.key_points))
        if not (notes.summary or notes.key_points):
            st.caption("No overall summary was generated for this run.")

    if not notes.audio_only:
        with result_tabs[1]:
            if frames:
                cols = st.columns(4)
                for i, frame_path in enumerate(frames):
                    with cols[i % 4]:
                        st.image(str(frame_path), caption=frame_path.stem.replace("frame_", ""), width="stretch")
            else:
                st.caption("No frames were kept for this run.")
