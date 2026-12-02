# v2d-core

The shared pipeline library for video2doc. One implementation of the algorithms
that turn a recording into structured notes; every front end (the CLI, the
Streamlit UI, `video2notes`'s Celery workers) is a caller, not a copy.

```
source -> frames -> dedup -> transcribe -> merge sentences
                                        \-> sections -> group -> group summaries -+
                                                                                   |
                                        overall summary <-----------------------+
                                                        (of the group summaries if
                                                         any, else the raw transcript)
                                        -> render (docx / pptx / transcript files)
```

Sections/groups are computed *before* the overall summary on purpose: when they
exist, the overall summary is built from the group summaries (a few KB of
already-condensed text) rather than the raw transcript (which can run to tens
of thousands of characters) -- long-context summarization is where small/local
models most often drift into markdown formatting, chattiness, or
invented-sounding filler instead of a clean, faithful paragraph.

## Layout

| Module | Stage |
|---|---|
| `source.py` | resolve a URL/path to a local media file (youtube / gdrive / zoho / local) |
| `video.py` | probe duration, extract candidate frames (fixed interval + scene change) |
| `vision.py` | drop blurry / blank / near-duplicate frames (pHash + sharpness) |
| `audio.py` | extract the audio track; cut per-section clips |
| `transcribe.py` | faster-whisper / OpenAI API / parse an external transcript; merge into sentences |
| `sections.py` | group frames into topically-coherent sections; group sections for summaries |
| `summarize.py` | `Summarizer` interface: local TextRank, OpenAI, Claude (Anthropic API, structured outputs), a local LLM via Ollama, `auto` (Claude → OpenAI → local, by which key is set) |
| `render/` | Word, PowerPoint, and `.srt/.txt/.json` transcript renderers. The PPTX renderer is self-contained: long content paginates onto extra slides instead of being truncated, and backchannel filler ("Right.", "Okay.") is dropped from the displayed transcript bullets (the Word doc keeps the complete verbatim transcript) |
| `types.py` | `Segment`, `Section`, `Group`, `Notes` -- the interchange model, serialised as a project's `notes.json` |
| `pipeline.py` | `RunContext`, `run_pipeline()` (with resume + progress events), `render_documents()` (renders an already-processed `Notes` on its own -- e.g. to regenerate after a hand-edited summary) |

## Design rules

- **No web/db/storage imports here.** If you need `fastapi`, `sqlalchemy`, or
  `boto3`, you are in the wrong package.
- **Function per stage, explicit arguments.** Config is threaded through as a
  `PipelineConfig`, never read from `os.environ` inside a stage.
- **Never hard-fail on missing AI config.** `summarizer="auto"`, a missing
  OpenAI or Anthropic key, an unreachable Ollama host, a Claude refusal, and
  `summarizer="ollama"` / `"claude"` all degrade to the local extractive
  summarizer rather than raising.
- **Frame filenames encode timestamps** (`frame_HH-MM-SS.jpg`) and are the join
  key between frames and transcript segments.

## Tests

```
pytest packages/core/tests -v
```

`test_pipeline_smoke.py` runs the whole pipeline for real (ffmpeg-generated
clip, real frame extraction / dedup / sectioning / local summarization /
docx+pptx build) with only the Whisper call mocked -- this is the primary
regression guard. `test_summarize.py` and `test_render_pptx.py` separately
unit-test the Ollama summarizer (mocked `requests`) and the PPTX renderer's
pagination/filler-filtering, respectively.
