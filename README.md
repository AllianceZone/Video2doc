# video2doc

Turn a video (YouTube URL, local file, or Google Drive / Zoho link) or a
standalone audio file into a **Word document and PowerPoint deck**. Frames get
grouped into topically coherent sections, each with its image(s), a short
audio clip, its transcript, and its own mini-summary — plus an overall summary
and key points up front.

## Pipeline

1. **Resolve input** — download from YouTube (`yt-dlp`), Google Drive (`gdown`),
   Zoho WorkDrive (best-effort direct download), or use a local file/folder.
   Audio-only files (mp3/wav/etc.) skip straight to transcription.
2. **Extract frames** — every N seconds (configurable) *and* on detected scene
   changes (`PySceneDetect`), saved with timestamped filenames.
3. **Deduplicate frames** — drops blurry, near-blank, and near-duplicate frames
   using perceptual hashing (`imagehash`) + Laplacian blur detection. When two
   frames are near-duplicates, the **sharper** one is kept, not just the earlier one.
4. **Transcribe audio** — local **faster-whisper**, the **OpenAI Whisper API**,
   or **your own transcript file** (timestamped or plain paragraphs). Choppy
   fragments are merged into full sentences before anything downstream uses them.
5. **Group into semantic sections** — consecutive frames whose transcript is
   topically similar get merged into one section instead of one entry per raw
   frame (capped by a time/frame-count limit so one long scene doesn't become
   one giant section). Each section gets: up to two representative images
   (first + last of the group), a short audio clip cut from that time window,
   its transcript, and (combined with a few neighboring sections) its own
   takeaway summary + key points.
6. **Summarize overall** — one summary paragraph + bullet key points for the
   whole recording, via OpenAI, a local LLM (Ollama), or a local TextRank-style
   extractive summarizer. Built from the section takeaway summaries when they
   exist (a few KB of already-condensed text), falling back to the raw
   transcript only when there are no sections (audio-only input, or
   `chunking.enabled: false`) — see "Summary & key points" below.
7. **Build outputs** — a Word doc and/or a PowerPoint deck with the overall
   summary/key points up front, then either the sectioned 4-part report or the
   classic one-entry-per-frame report, depending on settings. The PowerPoint
   deck is self-contained: long content spills onto extra slides rather than
   being truncated, and backchannel filler ("Right.", "Okay.") is left out of
   the displayed transcript bullets (the Word doc keeps the complete verbatim
   transcript).

## Two ways to run it

- **`app.py`** — a Streamlit UI: upload/link a video or audio file, choose how
  to transcribe and summarize, click Generate, then download the Word doc +
  PowerPoint deck. A **"Reopen a project"** tab lets you revisit any previous
  run, hand-edit its summary/key points, and regenerate the documents without
  re-processing anything.
- **`main.py`** — the command-line pipeline, driven entirely by `config/config.yaml`.
  Supports batch-processing a whole folder of videos/audio files and resuming
  interrupted runs.

## Setup

### 1. System dependency: ffmpeg

- **macOS:** `brew install ffmpeg`
- **Ubuntu/Debian:** `sudo apt-get install ffmpeg`
- **Windows:** download from https://ffmpeg.org/download.html and add to PATH

Verify with: `ffmpeg -version`

### 2. Python environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt   # installs the v2d_core pipeline library + Streamlit/CLI extras
```

> **GPU (optional, for faster local transcription):** if you have an NVIDIA GPU
> with CUDA set up, faster-whisper will use it automatically when
> `transcription.local_device: "auto"` (or set to `"cuda"` explicitly). Otherwise
> it runs on CPU — fine for `small`/`medium` models, just slower.

### 3. If using the OpenAI API for transcription

```bash
export OPENAI_API_KEY="sk-..."          # macOS/Linux
setx OPENAI_API_KEY "sk-..."            # Windows
```
And set `transcription.engine: "api"` in the config.

## Usage

### Option A: Streamlit UI (recommended for interactive use)

```bash
streamlit run app.py
```

Layout:
- **New report** tab — four cards, top to bottom: **Source** (upload a video
  or audio file, a YouTube / Google Drive / Zoho WorkDrive link, or a local
  path), **Transcript** (local Whisper, the OpenAI Whisper API, or your own
  transcript file), **AI summaries** (method for the overall summary and for
  the takeaway summaries, plus Claude/Ollama settings when picked), and
  **Report** (Word / PowerPoint, topical sections, audio notes). Then
  **Generate documents** runs the whole pipeline and builds the documents in
  one go.
- **Sidebar — Fine-tuning** — optional knobs with sensible defaults: frame
  extraction, duplicate/blurry/blank frame filtering, topical-section
  tuning, summary length and grouping, Word image width.
- **Results** — download the Word doc + PowerPoint deck (and the plain
  `.json`/`.txt`/`.srt` transcript files), with the summary and the kept
  frames in tabs below.

The look comes from the theme in `.streamlit/config.toml` (light and dark
variants -- switch from the app's ⋮ menu → Settings) and native Streamlit
elements; there's no injected CSS.

**Reopen a project to regenerate its reports.** On the **Reopen a project** tab, pick any previous `output/<name>/`
folder (or paste a folder path) that has a `notes.json`. Edit the summary/key
points if you like, then **Regenerate reports** rebuilds the Word doc and
PowerPoint deck straight from what's already on disk — no re-extraction, no
re-transcription, no video required. Useful after tweaking a report or if a
generated file got lost or deleted. Projects created by either the CLI or the
Streamlit UI itself can be reopened this way.

### Option B: Command line, config-driven

1. Edit `config/config.yaml`:
   - Set `input.source_type` (`youtube` | `local` | `local_folder` | `gdrive` | `zoho`) and `input.source`.
   - Adjust frame/dedup/transcription/summarization settings as needed.
2. Run:

```bash
python main.py --config config/config.yaml
```

**Batch mode:** set `input.source_type: "local_folder"` and `input.source` to a
folder path — every video file directly inside it gets processed, each into its
own `output/<video_name>/`.

**Resuming an interrupted run:** `pipeline.resume: true` (the default) makes
re-running skip any stage whose output already exists (extraction, dedup,
transcription). Delete the relevant subfolder/file under `output/<video_name>/`
to force that stage to redo.

3. Find your results in `output/<video_name>/`:
   - `notes.json` — the structured document (title, summary, key points, transcript,
     sections, groups). Source of truth; the Word/PowerPoint files are rendered from it.
   - `frames_raw/` — every extracted frame, before dedup (omitted if `keep_raw_frames: false`)
   - `frames_deduped/` — the frames actually used in the output documents
   - `transcript/` — `transcript.json` / `.txt` / `.srt` (+ `segments.raw.json`, used for resume)
   - `<Video_Name>.docx` — Word doc with summary, key points, frames + transcript
     (named after the video/project title; pin a fixed name via `output.docx_filename`
     in `config.yaml` if you'd rather every run produce the same filename)
   - `<Video_Name>.pptx` — matching PowerPoint deck (same naming rule, `output.pptx_filename`)

## Bringing your own transcript

If you already have a transcript (exported from YouTube, Otter.ai, Zoom, etc.),
skip Whisper entirely:

- **Streamlit UI:** choose "I already have a transcript file" under step 4 and
  upload it directly.
- **CLI:** drop the file into `input_transcripts/` (created next to `main.py`),
  then in `config/config.yaml` set:
  ```yaml
  transcription:
    engine: "external"
    external_transcript_dir: "input_transcripts"
    external_transcript_filename: "my_transcript.srt"   # your filename
  ```

Supported formats: `.srt`, `.vtt`, `.json` (a list of `{"start","end","text"}`
objects, or a whisper-style `{"segments": [...]}` object), or `.txt` with lines
like `[00:01:23] some text` (one segment per line; lines without a timestamp are
merged into the previous segment).

**Plain paragraph transcripts (no timestamps at all)** are also supported — e.g.
a meeting-recording export that's just blank-line-separated paragraphs of speech
with no per-line timing. In that case, each paragraph is spread proportionally
(by character length) across the video's actual runtime. This works best when
paired with a **locally uploaded video**, since that's how the pipeline knows the
exact duration to distribute against; frame/text pairing is naturally
approximate in this mode since there's no real timing data to anchor to.

## Handling large video files (up to ~2GB)

The Streamlit uploader defaults to a 200MB limit. This project raises it via
`.streamlit/config.toml` (`maxUploadSize = 2200`, in MB). If you need larger
files still, edit that file and increase the value further. Uploads are streamed
to disk in 16MB chunks rather than fully buffered, to keep memory usage
reasonable for large files.

## Semantic sections & audio notes

Controlled by `chunking` in the config (or, in the UI, the Report card's
toggles plus the sidebar's "Topical sections" and "Summary length & grouping"). On by
default -- this is the "image + audio note + transcript + takeaway summary"
report format. What it does:

- Walks through kept frames in order, computing how topically similar each
  frame's transcript text is to the next (TF-IDF cosine similarity). Similar,
  time-adjacent frames get merged into one section.
- Each section shows up to **two** representative images (first + last frame
  of the group) instead of every intermediate frame -- enough to see visual
  change without the clutter of near-identical entries.
- Cuts a short **audio clip** for that section's time window (`ffmpeg`), saved
  under `audio_notes/` in the output folder. In the Word doc it's a clickable
  hyperlink (keep the `audio_notes/` folder next to the `.docx` for it to
  resolve); in the PowerPoint deck it's embedded as a playable click-to-play
  icon directly on the slide.
- **Each section's transcript is the speech in its time window.** A sentence is
  attributed to the section its start falls in. A section that no sentence
  *starts* in — common when one long sentence spans several rapidly-changing
  frames — still shows any sentence that overlaps its window, so a section with
  audible speech is never labelled "(no speech detected in this section)".
- **Summaries are generated one level up from sections, not per-section.**
  Summarizing a single tiny 2-4-sentence section has nothing to compress --
  it just restates itself. Instead, several consecutive sections (`summary_
  group_size`, default 6, or capped by `max_summary_group_seconds`) get
  combined into one "takeaway" summary + key points, shown once above that
  stretch of sections. If a group still doesn't have enough transcript to
  meaningfully condense, no summary is shown for it at all, rather than
  faking one by repeating the transcript back.

Tune the section grouping via `similarity_threshold` (lower = merges more
aggressively), `max_chunk_seconds` (hard cap on section length regardless of
topic), and `max_frames_per_chunk`. Tune the summary grouping via
`summary_group_size` / `max_summary_group_seconds`, and `group_summary_method`
("local" = fast/free extractive, picks existing sentences; "ollama" = genuinely
written action items via a local LLM, no API key or internet;
"claude"/"openai"/"auto" = the same via a hosted API, one call per group). Set `chunking.enabled: false` to fall back to the
classic one-section-per-frame report instead.

## Bigger local Whisper models

`transcription.local_model` (or the UI's Transcript card → Model size) now includes the larger
options: `large-v2`, `large-v3` (most accurate), `large-v3-turbo` (nearly as
accurate, noticeably faster), and `distil-large-v3` (~6x faster than
large-v3 with a small accuracy trade-off). Rough memory needs: tiny/base/small
~1-2GB, medium ~5GB, large-*/turbo ~6-10GB (less with `local_compute_type:
"int8"`). The first run with a given model downloads it (up to ~3GB) and
caches it locally.

## Summary & key points

Controlled by `summarization` in the config (or the UI's AI summaries card;
lengths are under the sidebar's "Summary length & grouping"):

- **`method: "auto"`** (default) — uses Claude if `ANTHROPIC_API_KEY` is set,
  otherwise OpenAI if `OPENAI_API_KEY` is set, for a clean abstractive summary;
  with neither key it uses a local **extractive** summarizer (TF-IDF + TextRank
  via `scikit-learn` + `networkx`, no internet or API key required). A failed
  Claude/OpenAI call also falls back to local for that call.
- **`method: "local"`** — always use the local extractive summarizer. It picks
  the most "central" existing sentences rather than writing new ones, so
  quality depends on how clean the underlying transcript already is -- on a
  conversational transcript full of short back-and-forth ("Right.", "Okay."),
  it can rank those filler lines as "central" instead of anything substantive.
- **`method: "openai"`** — always use OpenAI (`openai_model`, default
  `gpt-4o-mini`). With no key set it logs a warning and uses local instead.
- **`method: "claude"`** — always use Anthropic's Claude API (`claude_model`,
  default `claude-opus-5-5`; `claude-sonnet-5-5` / `claude-haiku-5-5` are
  cheaper and faster). Needs an API key from
  [console.anthropic.com](https://console.anthropic.com) in `ANTHROPIC_API_KEY`
  (or the UI's key box) -- a claude.ai chat subscription doesn't include
  API access. Unlike the other LLM options it sends the whole transcript rather
  than the first 60K characters, and the `{summary, key_points}` JSON shape is
  enforced by the API (structured outputs) rather than just requested. Thinking
  effort is `medium`. On a safety refusal, Opus/Sonnet models are retried
  server-side on a fallback model Anthropic picks (`fallbacks: "default"`); any
  remaining failure -- no key, network error, refusal -- falls back to the local
  summarizer for that call. Very short text (under 4 sentences) returns an empty
  summary without an API call. In the UI, picking "Claude" for either summary
  level shows one "Claude (Anthropic)" panel in the AI summaries card with the
  model and key.
- **`method: "ollama"`** — a local LLM via [Ollama](https://ollama.com):
  genuinely written summaries and action items like OpenAI, but entirely local
  (no API key, no internet). Install Ollama, run it, then
  `ollama pull qwen2.5:3b` (the default -- ~2GB, a good balance of quality and
  speed on a CPU-only laptop; try `qwen2.5:1.5b` if it's too slow, or
  `qwen2.5:7b` if you have RAM to spare and want better quality). Set
  `ollama_model` / `ollama_host` if you're using a different model or a
  non-default host. Falls back to the local extractive summarizer automatically
  if Ollama isn't reachable. In the UI, picking "Ollama" shows a panel in the AI
  summaries card with a live "detected/not detected" status and a dropdown of
  models you've already pulled.

`group_summary_method` (under `chunking`, for the per-section-group takeaway
summaries) supports the same five values.

**The overall summary is built from the section-group takeaway summaries, not
the raw transcript, whenever sections exist** (i.e. `chunking.enabled: true`
and there's at least one section) — in both the CLI and the Streamlit UI. A
full transcript can run to tens of thousands of characters, and that's exactly
where small/local models tend to drift into markdown formatting, chattiness, or
invented-sounding filler instead of a clean paragraph -- a few KB of
already-condensed group summaries is both shorter and cleaner input. Only the
raw transcript is used when there are no sections (audio-only input, or
`chunking.enabled: false`). Don't like the result? Use "Reopen a project" to
hand-edit the summary/key points and regenerate, without re-processing anything.

Both the Word doc and PPTX get a Summary section/slide and a Key Points
section/slide up front, in addition to the per-frame pairing.

## Audio-only input (mp3/wav/etc., no video)

Upload or point at an audio file instead of a video — `.mp3`, `.wav`, `.m4a`,
`.flac`, `.ogg`, `.aac`, `.wma`, `.opus` are all recognized automatically by
extension. Frame extraction and deduplication are skipped entirely (there's no
video to pull frames from); you still get local Whisper / OpenAI API /
bring-your-own transcription, a summary + key points, and a Word doc +
PowerPoint deck — just built around the full transcript instead of
frame-by-frame pairing.

- **Streamlit UI:** choose "Upload audio only (mp3/wav/etc.)" as the input source.
- **CLI:** point `input.source` at an audio file (or a folder containing a mix
  of video and audio files, with `source_type: "local_folder"`) — the type is
  auto-detected per file.

## Tuning tips

- **Too many near-duplicate frames kept?** Lower `dedup.hamming_threshold`
  isn't right — *raise* it (allows more difference to still count as duplicate).
- **Losing frames you wanted?** Lower `dedup.blur_threshold` /
  `dedup.blank_std_threshold` to be less aggressive, or set `dedup.enabled: false`.
- **Scene detection too trigger-happy (lots of extra frames)?** Raise
  `frame_extraction.scene_threshold` (e.g. 35-40).
- **Transcription slow?** Use a smaller `transcription.local_model`
  (e.g. `small` or `base`) or switch to `transcription.engine: "api"`.
- **Zoho link fails to download?** Zoho WorkDrive doesn't offer a clean public
  download API. Download the file manually via browser, then set
  `input.source_type: "local"` and point `input.source` at the downloaded file.

## Project structure

```
video2doc/
├── config/config.yaml         # all settings live here (CLI mode)
├── .streamlit/config.toml     # raises upload limit to ~2GB
├── requirements.txt
├── app.py                     # Streamlit UI on v2d_core (Run -> Export; "Reopen a project" to regenerate)
├── main.py                    # CLI on v2d_core: reads config.yaml (single, batch, resume)
├── input_transcripts/         # drop bring-your-own transcript files here (CLI mode)
├── packages/core/             # v2d_core — the pipeline library (see packages/core/README.md)
│   └── src/v2d_core/          #   source · video · vision · audio · transcribe · sections
│                              #   summarize · render/ · types (Notes) · config · pipeline
└── output/                    # generated per-run (git-ignored)
```
