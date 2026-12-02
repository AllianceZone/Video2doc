# CLAUDE.md

Guidance for Claude (or any AI coding assistant) working in this repository.

## What this repository is

This repo contains **one shared pipeline library and two front ends** for it — both turn
a video or audio recording into a structured Word doc + PowerPoint deck (frames/sections,
transcript, AI summary, key points):

| | `packages/core/` | `Video2doc/` (repo root) | `Video2doc/video2notes/` |
|---|---|---|---|
| What it is | The pipeline library (`v2d_core`) | Single-user desktop front end | Multi-user async backend front end |
| Interface | imported by the other two | Streamlit UI (`app.py`) or CLI (`main.py`) | REST API (FastAPI) + Celery workers |
| State | none (takes/returns paths + objects) | Files on disk under `output/` | Postgres/SQLite + S3/MinIO/local filesystem |
| Config | `PipelineConfig` (`config.py`) | `config/config.yaml` (CLI) or UI widgets (main-page cards + sidebar fine-tuning) | `.env` / `Settings` + per-request overrides |

**The pipeline is `v2d_core` and only `v2d_core`.** `video2doc/main.py`, `video2doc/app.py`,
and `video2notes/workers/*.py` all import it — there is no second copy. A bug fix or
algorithm change goes in `packages/core/` once.

Start with `packages/core/README.md`, then `README.md` (repo root) and
`video2notes/README.md` — all kept up to date; this file only orients you around them.

## Running things

### `video2doc` (root)

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt            # includes `-e packages/core` (the v2d_core library)
# ffmpeg must be on PATH

streamlit run app.py                       # interactive UI
python main.py --config config/config.yaml # CLI, config-driven, supports batch + resume
```

### `video2notes`

```bash
cd video2notes
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt             # includes `-e ../packages/core`

export CELERY_TASK_ALWAYS_EAGER=true        # zero-dependency local dev (SQLite + local fs, synchronous tasks)
uvicorn main:app --reload                   # docs at /docs

# OR, for real async processing:
docker compose up --build                   # Postgres + Redis + api + worker (build context = repo root); local-fs storage, no MinIO
docker compose exec api python -c "from database import init_db; init_db()"   # first run: create tables (no Alembic yet)
```

### Tests

```bash
pytest packages/core/tests -v               # the pipeline, standalone
cd video2notes && pytest tests/ -v          # the pipeline through the API + workers + DB + storage
```

Both `test_pipeline_smoke.py` files run the **entire pipeline for real** (ffmpeg-generated
test video, real frame extraction/dedup/sectioning/audio-notes/local summarization/
docx-pptx building) with only the Whisper model call mocked. `packages/core/tests` is the
fast primary guard; `video2notes/tests` additionally covers the worker/DB/storage
wiring. There is no automated test for the Streamlit UI — after changing `app.py`, drive
it (`streamlit run app.py`, or `streamlit.testing.v1.AppTest`) before calling it done.

## Repository conventions to follow

- **Module-per-concern, function-per-stage.** `v2d_core/` is one file per pipeline
  stage (source, video, vision, audio, transcribe, sections, summarize, render/) with
  small, mostly-pure functions taking explicit arguments — not classes with hidden
  state. Follow this shape when adding a stage rather than introducing a new pattern.
- **Every module gets a module-level docstring** explaining what it does and, often,
  *why* it's built the way it is (see `v2d_core/summarize.py`, `v2d_core/sections.py`,
  `v2d_core/pipeline.py`). Preserve this — the docstrings carry real design rationale
  (e.g. why summaries are generated one level up from sections, why near-duplicate
  frames keep the sharper one, why a tiny amount of transcript returns an empty summary,
  why section transcript attribution is overlap-aware).
- **`v2d_core` imports no web framework, no ORM, no storage SDK.** If you need
  `fastapi`, `sqlalchemy`, `boto3`, or `streamlit` inside `packages/core/`, the boundary
  has broken — that logic belongs in a front end.
- **Logging, not print.** `v2d_core` modules use `get_logger("<module>")` (→
  `v2d.<module>`); front ends call `configure_logging()` once at startup. Don't add
  `print()`.
- **Config flows through explicit parameters, not globals.** Front ends read
  `config.yaml` / UI widgets / `Settings` and pass values as keyword arguments
  (or a `PipelineConfig`) into `v2d_core` functions. When adding a new tunable, thread
  it through — don't reach for `os.environ` inside a pipeline function.
- **Never hard-fail on missing AI/API config.** `summarization.method: "auto"` /
  `llm_provider` degrade to the local, no-API-key extractive summarizer (TF-IDF +
  TextRank) rather than crashing. Keep this intact in `v2d_core/summarize.py`.
- **Resume / idempotency.** `v2d_core.pipeline.run_pipeline` (used by the CLI) skips a
  stage when `config.resume` is set and its output already exists. If you change what a
  stage writes or where, update the resume checks in `pipeline.py` to match.
- **Frame filenames encode timestamps** (`frame_HH-MM-SS.jpg`) and are the join key
  between frames and transcript segments (`v2d_core/timecode.py`). Don't change this
  format without updating every parser.
- **`video2notes` workers are stateless between stages.** Each Celery task
  (`workers/*.py`) opens its own short DB session (`workers/common.db_session`),
  downloads what it needs from `storage.get_storage()` into a temp dir, calls
  `v2d_core` functions, uploads results, and enqueues the next task. Don't hold a DB
  session or local files open across a stage boundary.
- **Storage is behind a small abstract interface** (`video2notes/storage/s3.py:
  StorageBackend`); the **summarizer** likewise (`v2d_core/summarize.py:Summarizer`).
  Add backends/providers by implementing the interface and wiring the factory
  (`get_storage()`, `get_summarizer()`) — callers never import `boto3` / `openai`.

## Known gotchas

- **`bcrypt` is pinned `<4.0`** in `video2notes/requirements.txt` — passlib 1.7.4's
  backend self-test breaks against bcrypt 4.x's changed internals. If you bump passlib,
  re-check this; the comment in `requirements.txt` explains the workaround (or switch
  `api/security.py` to call `bcrypt` directly).
- **`ffmpeg`/`ffprobe` must be on `PATH`** — `v2d_core/ffmpeg.py` falls back to the
  `imageio-ffmpeg` static binary for `ffmpeg` *only if* that optional dep is installed
  (`pip install -e "packages/core[bundled-ffmpeg]"`); `ffprobe` has no fallback.
- **`init_db()`'s `create_all` is dev-only.** It's only invoked automatically against
  SQLite in `video2notes/main.py`'s lifespan hook. Production against Postgres needs
  Alembic migrations (not yet set up — see `video2notes/README.md`'s "Known
  limitations").
- **Search in `video2notes/api/search.py` is plain `ILIKE`.** Fine at small scale;
  swapping in pgvector is called out explicitly as the intended upgrade path and should
  not require changing the `/search` endpoint's contract.
- **Large file uploads are streamed, not buffered**, in both projects (`app.py`'s
  Streamlit uploader, `video2notes/api/videos.py`'s `/videos/upload`) — 16MB chunks via
  `shutil.copyfileobj`. Keep this pattern for anything else that accepts a large upload;
  don't read an `UploadFile`/Streamlit file into memory whole.
- **`.streamlit/config.toml` raises the upload cap to ~2.2GB** (`maxUploadSize`). If
  Streamlit uploads start failing for large files, check this file before assuming it's
  a code bug.
- **`_ui_uploads/`, `output/`, `input_transcripts/`, `video2notes/local_storage/` are
  data directories**, not source — don't treat their contents as part of the codebase
  to review or refactor. They're git-ignored.
- **A running `streamlit run app.py` process does not pick up `v2d_core` edits.**
  Streamlit reruns `app.py`'s top-level code on each interaction/save, but Python only
  imports an already-loaded module once per process — editing
  `packages/core/src/v2d_core/*.py` (an editable install `app.py` imports from) has no
  effect on a server that was already running when the edit landed, even though the
  file on disk is correct. Symptom: generated output (or an error like `ImportError:
  cannot import name 'x'`) reflects OLD code minutes-to-hours after a fix was made.
  Diagnose by checking the fix's commit/edit time against the output file's mtime, and
  by importing the module fresh (`python -c "import v2d_core.render.pptx as p;
  print(p.__file__)"`) to confirm the *installed* code is actually correct — if it is,
  the fix is real and the running process is just stale. The only fix is a full
  restart (Ctrl+C, then `streamlit run app.py` again) — not a code change, and not
  re-running the pipeline from the same stale process. Same applies to `main.py` and
  any long-lived `video2notes` worker process. **Whenever you change anything under
  `packages/core/src/v2d_core/`, tell the user to restart their running Streamlit/CLI/
  worker process** rather than waiting for them to notice stale output.
- **`streamlit.testing.v1.AppTest` can crash on its own harness bug, not a real one.**
  Adding practically any widget to a stage and then driving *two or more* `st.rerun()`
  stage transitions (e.g. `setup` → an intermediate stage → `done`) inside *one*
  `AppTest` process can raise `KeyError: st.session_state has no key "$$ID-..."` / a
  named widget key from inside `get_widget_states()` — reproduced (Streamlit 1.60) with
  trivial unrelated widgets, regardless of type or position, as soon as two stage
  transitions happen in the same test process (`app.py` is currently only two stages,
  `setup` → `done`, i.e. one transition, so this isn't currently triggered — but watch
  for it if a future change adds an intermediate stage back). It did not reproduce
  testing a feature in isolation, nor as a live
  `streamlit run` exception — real browsers only ever send state for widgets currently
  on the page, so there's no "stale widget replay" for this to hit. If you see this
  error, don't assume your new code is broken; verify in isolation (one stage's worth
  of interaction per `AppTest`, or a live server) before chasing it as a real bug.

## When making changes

- The pipeline lives in `packages/core/` (`v2d_core`) — one copy. Fix bugs and change
  algorithms there; the front ends (`main.py`, `app.py`, `video2notes/workers/*`) are
  thin adapters.
- If a change affects the pipeline's *behavior* (thresholds, grouping logic, summary
  triggering, document layout), update the corresponding README section — all three
  READMEs document exact current behavior, not aspirational docs, and users tune
  `config.yaml` / request payloads against them.
- After changing anything in `v2d_core`, run `pytest packages/core/tests -v`. If you
  touched the transcription boundary, worker wiring, storage, or the API, also run
  `cd video2notes && pytest tests/ -v`. After changing `app.py`, drive the Streamlit UI.
