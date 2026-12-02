# Architecture

This repository contains two implementations of the same product idea, at two different
points on the maturity curve. This document describes both, how they relate, and the
pipeline they share conceptually.

1. **`video2doc`** (repo root) — a single-user, single-process Streamlit UI + CLI tool.
   Runs entirely on one machine, writes results to local disk.
2. **`video2notes`** (`video2notes/`) — a multi-user, horizontally-scalable async backend:
   FastAPI + Celery + Postgres/SQLite + S3/MinIO/local filesystem. Built to be driven by
   a web app, mobile app, desktop app, or `video2doc` itself, all through the same REST
   API.

Both convert a video or audio recording into: a deduplicated set of representative
frames, a timestamped transcript, topically-grouped "sections", AI-written (or
extractive) summaries at both the whole-recording and section-group level, and generated
Word/PowerPoint documents.

---

## 1. `video2doc` — desktop tool

Two thin front ends over `v2d_core` (§3). Neither contains pipeline algorithms;
they read settings, resolve the source, call `v2d_core`, and present the result.

### 1.1 Entry points

- **`main.py`** — CLI. Reads `config/config.yaml` (via PyYAML) into a dict,
  turns it into a `v2d_core.config.PipelineConfig` (`PipelineConfig.from_legacy_yaml`
  maps the historical key names — `chunking` → `sectioning`, the
  `external_transcript_dir`/`_filename` pair → one path), builds a `RunContext`, and
  calls `v2d_core.pipeline.run_pipeline` then `render_documents`. Additionally:
  - **Batch mode** (`input.source_type: local_folder`): iterates every video/audio file
    directly inside a folder, each into its own `output/<name>/`.
  - **Resume** (`pipeline.resume: true`, default on): `run_pipeline` skips a stage when
    its output already exists (`frames_raw/`, `frames_deduped/`,
    `transcript/segments.raw.json`). Delete the relevant subfolder/file to force a redo.
- **`app.py`** — Streamlit UI. A thin wrapper around the same two calls as `main.py` --
  settings live in widgets instead of `config.yaml` (the per-run choices in four
  bordered cards on the "New report" tab -- Source, Transcript, AI summaries, Report --
  and the fine-tuning knobs in the sidebar), and get turned into a
  `PipelineConfig` the same way, then `run_pipeline` + `render_documents` do the work.
  The sidebar is defined first in the script so its values exist when the Generate
  handler builds the config. Styling is the theme in `.streamlit/config.toml` plus native
  elements (no injected CSS).
  Two-stage session state: `setup` (pick a source and options, click Generate -- runs
  the whole pipeline and renders the documents in one action) → `done` (download the
  results). `RunContext.on_event` is wired to `st.status(...)` for live per-stage
  progress. `cfg.resume` is forced `False` here (unlike the CLI) so an interactive Run
  always reflects the settings just chosen rather than silently reusing a previous run's
  intermediate output. See §1.3 for the "Reopen a project" panel.

### 1.2 Output layout (per run)

```
output/<video_title>/
├── notes.json             # the structured document — source of truth (v2d_core.types.Notes)
├── frames_raw/            # every extracted frame, pre-dedup (kept unless keep_raw_frames: false)
├── frames_deduped/        # frames actually used downstream
├── audio_notes/           # per-section audio clips (sectioned mode)
├── transcript/            # transcript.json / .txt / .srt  (+ segments.raw.json for resume)
├── audio.wav              # extracted 16kHz mono track (local/api transcription)
├── <Video_Title>.docx     # named after notes.title (slugified) unless pinned in config
└── <Video_Title>.pptx
```

### 1.3 Reopening a project to regenerate reports

The Setup screen's "Reopen a project" tab loads any `output/<name>/notes.json`
(`v2d_core.types.Notes.load`), lets the user re-edit the overall summary/key points,
and calls `v2d_core.pipeline.render_documents(notes, ctx)` directly — no source media,
frame extraction, or transcription involved. `render_documents` alone decides the
layout (audio-only / sectioned / per-frame) purely from what's in `notes`, which is why
it's also the function `main.py` calls after `run_pipeline`. The edited notes are saved
back to `notes.json` on regenerate.

---

## 2. `video2notes` — backend service

### 2.1 High-level topology

```
                     Web / Mobile / Desktop client
                                │
                                ▼
                    FastAPI  (main.py, api/*)  ── JWT auth (api/auth.py, api/security.py)
                                │
                  ┌─────────────┴─────────────┐
                  ▼                             ▼
             PostgreSQL/SQLite              Object storage
           (models/* — one row per          (S3 / MinIO / local filesystem
            video/frame/section/note)        fallback — storage/s3.py)
                  │                             │
                  └─────────────┬───────────────┘
                                 ▼
                     Celery job queue (Redis broker,
                     or synchronous in-process when
                     CELERY_TASK_ALWAYS_EAGER=true)
                                 │
      ┌──────────────┬───────────────────┬────────────────────┐
      ▼              ▼                   ▼                    ▼
 workers/        workers/            workers/             workers/
 screenshots.py  transcription.py    audio.py             summarization.py
 resolve source, extract audio,      group sections,      group sections for
 extract+dedup   transcribe          cut audio-note        summary, call LLM,
 frames                              clips                 build docx/pptx,
      │              │                   │                 mark COMPLETED
      └──────────────┴───────────────────┴─────────────────────┘
                                 │
                          v2d_core  (the shared pipeline library — frame
                          extraction, dedup, transcription, sectioning,
                          summarization, docx/pptx rendering; see §3)
```

Each Celery task is self-contained: it opens its own short DB session
(`workers/common.py:db_session`), pulls whatever inputs it needs from object storage into
a `tempfile.TemporaryDirectory` (`workers/common.py:temp_workdir`), does its work, uploads
outputs, updates Postgres, and enqueues the next stage's task by importing and calling
`.delay(video_id)`. No task holds state in process memory across a stage boundary, so
workers can run on different machines and scale independently of the API and of each
other (e.g. run 5 `transcription` workers and 1 `summarization` worker).

### 2.2 Video processing state machine

`models/video.py:VideoStatus`:

```
PENDING → RESOLVING_SOURCE → EXTRACTING_FRAMES → DEDUPLICATING → TRANSCRIBING
        → SUMMARIZING → BUILDING_DOCUMENTS → COMPLETED
                                            ↘ FAILED (from any stage, via mark_failed())
```

Audio-only input skips `EXTRACTING_FRAMES`/`DEDUPLICATING` (set directly to
`TRANSCRIBING` from `workers/screenshots.py`), and `workers/audio.py` skips section
grouping entirely (going straight to `SUMMARIZING`) when chunking is disabled or there
are no frames — falling back to the audio-style transcript report in
`workers/summarization.py`.

### 2.3 Data model (`models/`)

```
User 1───* Video 1───* TranscriptSegment
                 │
                 ├──* Frame ────* (optional) Section
                 │                     │
                 ├──* Section──1 SummaryGroup   (Section.group_id nullable until
                 │                                grouped by workers/summarization.py)
                 ├──* SummaryGroup
                 │
                 └──1 Note   (overall summary/key points + docx/pptx/transcript storage keys)
```

- **`Video`** — one processing job. Tracks `status`/`progress_pct`/`error_message`
  through the pipeline, and stores a full **snapshot** of the settings used
  (`pipeline_config: JSON`) so a run is reproducible and auditable independent of later
  changes to server defaults.
- **`Frame`** — one deduplicated frame; `section_id` + `is_representative` link it to
  the Section it belongs to and whether it's one of that section's up-to-2 shown images.
- **`TranscriptSegment`** — one sentence-level segment (post `merge_into_sentences`),
  `order_index` preserves original order.
- **`Section`** — a semantically-grouped chunk (image(s) + audio note + transcript);
  belongs to a `SummaryGroup` once `workers/summarization.py` runs.
- **`SummaryGroup`** — several Sections combined for one real, non-degenerate takeaway
  summary + key points.
- **`Note`** — the video-level summary/key points plus storage keys for the generated
  docx/pptx/transcript(json/srt/txt) artifacts.

All primary keys are UUID strings (`models/base.py:IDMixin`); every table gets
`created_at`/`updated_at` (`TimestampMixin`).

### 2.4 API surface (`api/`, all under `/api/v1`)

| Router | Endpoints | Notes |
|---|---|---|
| `auth.py` | `POST /auth/register`, `POST /auth/login`, `GET /auth/me` | JWT (`python-jose`), OAuth2-password-flow compatible (works with Swagger's Authorize button) |
| `videos.py` | `POST /videos`, `POST /videos/upload`, `GET /videos`, `GET /videos/{id}`, `GET /videos/{id}/sections`, `GET /videos/{id}/frames/{frame_id}/image`, `GET /videos/{id}/download/{fmt}`, `DELETE /videos/{id}` | `/videos` = URL/path sources (youtube/gdrive/zoho/local_path); `/videos/upload` = direct multipart upload, streamed to storage in 16MB chunks. Both enqueue `workers.screenshots.process_frames` |
| `notes.py` | `GET /notes/{video_id}`, `PATCH /notes/{video_id}` | Edit summary/key points post-hoc; `regenerate_documents=true` re-enqueues `workers.summarization.process_summarization` |
| `search.py` | `GET /search?q=` | `ILIKE` across `TranscriptSegment.text`, `SummaryGroup.summary`, `Note.summary`, scoped to the caller's own videos |

Ownership is enforced per-request (`_get_owned_video` / `_get_owned_note` — 404, not
403, on access to another user's video, to avoid leaking existence). Downloads either
redirect to a presigned S3 URL or stream bytes directly, depending on whether an S3
endpoint is configured (`api/videos.py:_stream_or_redirect`).

### 2.5 Pluggable backends

**Storage** (`storage/s3.py`) — `StorageBackend` ABC with `put_file`/`put_bytes`/
`get_bytes`/`get_file`/`presigned_url`/`delete`/`exists`. Two implementations:
`S3StorageBackend` (boto3, works against real AWS S3 or MinIO via `s3_endpoint_url`) and
`LocalStorageBackend` (plain filesystem under `local_storage_dir`, same key scheme).
`get_storage()` picks S3 if any S3 config is present, else falls back to local
filesystem if `use_local_storage_fallback` (default true) — so the service runs with
zero external dependencies out of the box.

**Summarizer** (`v2d_core/summarize.py`) — `Summarizer` ABC with a single
`summarize(text, style, max_summary_sentences, max_key_points)` method.
`LocalTextRankSummarizer` (TF-IDF + PageRank extractive, no API key, no model --
tends to rank short filler like "Right."/"Okay." highly on conversational
transcripts), `OpenAISummarizer` (genuine synthesis via a hosted chat model),
`ClaudeSummarizer` (genuine synthesis via Anthropic's Claude API, default
`claude-opus-5-5`: structured outputs enforce the JSON shape, the whole text is
sent with no 60K-character cap, effort `medium`, server-side refusal fallback
on Opus/Sonnet models; every failure raises so the wrapper can degrade it),
`OllamaSummarizer` (genuine synthesis via a *local* LLM through
[Ollama](https://ollama.com) — no API key, no internet, default model
`qwen2.5:3b`; needs Ollama installed, running, and the model pulled), and
`FallbackSummarizer` (wraps a primary summarizer with a fallback, used for
`"auto"` (Claude or OpenAI → local), `"claude"` (Claude → local) and `"ollama"`
(Ollama → local), per call, so one failure doesn't sink the whole run).
`get_summarizer(method, ...)` builds the right one; `"auto"` prefers Claude
when an Anthropic key is set, then OpenAI, then local. `workers/summarization.py` reads the per-request
`pipeline_config["llm_provider"]` (falling back to `settings.llm_provider`) plus
`settings.openai_api_key` / `settings.anthropic_api_key` / `settings.claude_model` /
`settings.ollama_model` / `settings.ollama_host`,
keeping the "never hard-fail on missing AI config" behavior. `ollama_available()`
/ `list_ollama_models()` are small reachability/discovery helpers front ends use
to show a live status hint and populate a model picker (see `app.py`'s AI summaries card).

### 2.6 Deployment (`docker-compose.yml`, `Dockerfile`)

Four services: `postgres` (16-alpine), `redis` (7-alpine, Celery broker+backend),
`api` (uvicorn, port 8000), `worker` (`celery -A celery_app worker --concurrency=2`).
`api` and `worker` share the same image/build (`Dockerfile`: `python:3.11-slim` +
`ffmpeg`/`libgl1`/`libglib2.0-0` for opencv) and the same environment variables;
only the `command` differs. Both depend on the two infra services being
`service_healthy` before starting.

There is no object-storage service: MinIO stopped publishing its Docker images,
so the stack uses `LocalStorageBackend`. Both `api` and `worker` bind-mount
`video2notes/` at `/app` with `LOCAL_STORAGE_DIR=/app/local_storage`, so they
share one host folder — the hand-off point between stages. Setting `S3_*` on
both services switches to `S3StorageBackend` with no code change.

The build context is the **repository root** (`docker-compose.yml` sets
`context: ..`, `dockerfile: video2notes/Dockerfile`, with a root `.dockerignore`)
so the shared `packages/core` (`v2d_core`) is available to `COPY`; the Dockerfile
copies it to `/packages/core` before `pip install -r requirements.txt`, which
picks it up via the `-e ../packages/core` line.

For local dev without Docker: `pip install -e packages/core` once, then
`CELERY_TASK_ALWAYS_EAGER=true` runs Celery tasks synchronously in-process, and
unset `DATABASE_URL`/`S3_*` default to SQLite + local filesystem — the same code
path the test suite uses.

### 2.7 Testing

`tests/test_pipeline_smoke.py` is an end-to-end integration test: registers a user,
generates a real short video with `ffmpeg` (`testsrc` + `sine` lavfi sources), uploads
it through the actual API, and runs the **entire pipeline synchronously** (frame
extraction, dedup, chunking, audio-note clipping, local-provider summarization,
docx/pptx building, storage, DB) with only the Whisper model call mocked (patched to
return fixed segments, avoiding a model download in CI). Asserts the video reaches
`COMPLETED` with real generated documents, that `/search` finds transcript content, and
that `PATCH /notes/{id}` editing works. `tests/test_storage.py` separately exercises the
S3 backend against a mocked S3 (`moto`).

---

## 3. The shared pipeline: `v2d_core`

The pipeline used to be implemented twice (`video2doc/src/*` and
`video2notes/pipeline/*` + `llm/*`), kept in sync by hand. It is now **one
importable library**, `packages/core` (`v2d_core`), that both front ends depend
on. `video2doc/src/`, `video2notes/pipeline/`, and `video2notes/llm/` have all
been removed.

| Concept | `v2d_core` module |
|---|---|
| Source resolution (youtube / gdrive / zoho / local) | `source.py` (`resolve_source`) |
| Frame extraction | `video.py` (`extract_frames`, `get_media_duration`) |
| Frame dedup + sharpness | `vision.py` (`deduplicate_frames`, `sharpness_score`) |
| Audio track + per-section clips | `audio.py` (`extract_audio_track`, `extract_audio_clip`) |
| Transcription (local / api / external) + sentence merge | `transcribe.py` |
| Semantic sectioning + summary grouping | `sections.py` (`compute_sections`, `group_sections_for_summary`) |
| Summarization (local TextRank / OpenAI / auto) | `summarize.py` (`get_summarizer`, `summarize_group`) |
| Word / PowerPoint / transcript rendering | `render/` (`build_sections_*`, `build_frames_*`, `build_audio_*`, `write_transcript_files`) |
| Interchange model | `types.py` (`Notes`, `Section`, `Group`, `Segment`) |
| Config | `config.py` (`PipelineConfig`) |
| Orchestration + resume + progress events | `pipeline.py` (`RunContext`, `run_pipeline`, `render_documents`) |

**Who calls it:** `video2doc/main.py` (CLI) and `video2doc/app.py` (Streamlit) both
build a `PipelineConfig` + `RunContext` and call `run_pipeline` + `render_documents`
(`app.py`'s "Reopen a project" panel calls `render_documents` alone, against a loaded
`Notes`, skipping the rest of the pipeline entirely); `video2notes/workers/*.py` call
the stage functions directly between DB/storage operations. `video2notes/config.py`'s
`Settings` still mirrors `video2doc/config/config.yaml`; the worker layer translates
those into `v2d_core` call arguments (it does not yet build a `PipelineConfig`).

`packages/core/tests/test_pipeline_smoke.py` and
`video2notes/tests/test_pipeline_smoke.py` both exercise the full path.

---

## 4. Known architectural limitations (as of the current codebase)

- **No DB migrations.** `init_db()` is `create_all`-only, invoked automatically against
  SQLite; Postgres in production needs Alembic set up separately (not yet present).
- **Search is `ILIKE`, not semantic.** Fine at small scale; the intended upgrade is a
  pgvector similarity query over embedded transcript/summary text, designed to slot in
  without changing the `/search` endpoint's contract.
- **No rate limiting / request quotas** on the API.
- **`pipeline/vision.py` only scores/deduplicates frames** — no OCR or VLM-based
  captioning yet, though the module is structured to add either without touching the
  rest of the pipeline.
- **Zoho WorkDrive download is best-effort** in both implementations (plain HTTP GET,
  no official public download API) — links requiring login/session cookies require a
  manual download + `local`/`local_path` source type instead.
- **CORS is wide open** (`allow_origins=["*"]`) in `video2notes/main.py`, explicitly
  flagged in-code as needing tightening for production.
