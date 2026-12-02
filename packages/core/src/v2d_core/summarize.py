"""Summarization: a small ``Summarizer`` interface with five implementations.

  - ``LocalTextRankSummarizer`` -- TF-IDF + cosine + PageRank over sentences.
    No API key, no internet, no model download. Can only *select* existing
    sentences, so it tends to rank short filler ("Right.", "Okay.") highly on
    conversational transcripts.
  - ``OpenAISummarizer`` -- genuine synthesis / paraphrase via a hosted chat model.
  - ``ClaudeSummarizer`` -- genuine synthesis via Anthropic's Claude API. Uses
    structured outputs, so the ``{"summary", "key_points"}`` shape is enforced
    by the API rather than merely requested in the prompt, and -- unlike the
    other LLM backends -- sends the whole text instead of capping it at 60K
    characters (Claude's context window is 1M tokens).
  - ``OllamaSummarizer`` -- genuine synthesis via a *local* LLM through Ollama
    (https://ollama.com) -- no API key, no internet, but needs Ollama installed,
    running, and the model pulled. Default model: ``qwen2.5:3b`` (~2GB, Ollama's
    default Q4_K_M quantization) -- chosen for reliably following a strict
    "respond with only this JSON shape" instruction at a size that still runs
    acceptably on a CPU-only laptop; ``qwen2.5:1.5b`` trades quality for speed
    on weaker machines, ``qwen2.5:7b`` trades speed for quality with more RAM.
  - ``FallbackSummarizer`` -- wraps any of the above with a fallback (used for
    ``"auto"``, ``"ollama"`` and ``"claude"``), so a transient failure on one
    group doesn't sink the whole run.

IMPORTANT: summarizing a tiny amount of text has nothing to compress -- every
implementation returns an EMPTY summary below ``MIN_SENTENCES_FOR_SUMMARY``
rather than parroting the input back. Callers group enough transcript together
first. Never hard-fail on missing AI config -- degrade to local.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from typing import Optional, TypedDict

from .log import get_logger
from .transcribe import split_sentences

logger = get_logger("summarize")

# Below this many sentences there usually isn't enough material to compress into
# something meaningfully shorter -- return empty rather than restate it.
MIN_SENTENCES_FOR_SUMMARY = 4

DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
# Effort is Claude's thinking-depth / token-spend dial. Claude Opus 5.5 defaults
# to "medium" anyway; it's set explicitly because Sonnet 5.5 defaults to "high",
# and summarizing a transcript slice doesn't need deep reasoning.
DEFAULT_CLAUDE_EFFORT = "medium"
# Models that accept the server-side refusal fallback (``fallbacks: "default"``:
# if a safety classifier declines, the API re-runs the request on a model
# Anthropic picks for that refusal category, inside the same call). Claude
# Haiku 5.5 has no server-side fallback and older models predate it -- for those
# a refusal raises, and FallbackSummarizer degrades that one call to local.
_SERVER_FALLBACK_MODEL_PREFIXES = ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5", "claude-mythos-5")
_SERVER_FALLBACK_BETA = "server-side-fallback-2026-07-01"

# JSON schema for Claude's structured output -- the same shape _build_prompt
# asks every LLM backend for in prose.
_SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "key_points": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "key_points"],
    "additionalProperties": False,
}


class SummaryResult(TypedDict):
    summary: str
    key_points: list[str]


_EMPTY: SummaryResult = {"summary": "", "key_points": []}


class Summarizer(ABC):
    """Implement ``summarize()``. Anything else (translation, Q&A over a
    transcript) can be added the same way later without touching callers."""

    @abstractmethod
    def summarize(self, text: str, style: str = "narrative",
                  max_summary_sentences: int = 5, max_key_points: int = 8) -> SummaryResult:
        """``style``: ``"narrative"`` (descriptive paragraph + general points) or
        ``"action_items"`` (decisions / action items / takeaways)."""
        raise NotImplementedError


# Backwards-compatible alias for the old name.
LLMProvider = Summarizer


_NO_MARKDOWN = (
    "Do not use markdown formatting anywhere in your answer -- no **bold**, no "
    "numbered or bulleted lists, no headings. Every key point is one plain-text "
    "string in the key_points array, not a line in the summary."
)


def _build_prompt(text: str, style: str, max_summary_sentences: int, max_key_points: int,
                  max_chars: Optional[int] = 60000) -> str:
    """Shared prompt for every LLM-backed summarizer (OpenAI, Ollama, Claude).
    ``max_chars`` caps the transcript for smaller-context models; ``None`` sends
    it whole (Claude)."""
    text = text[:max_chars]
    if style == "action_items":
        return (
            "You are extracting the substance from a slice of a meeting/video transcript -- "
            "not just restating what was said, but identifying what actually matters. "
            "Respond with ONLY a JSON object (no markdown fences, no preamble) in this exact "
            f"shape: {{\"summary\": \"1-2 sentence plain-language summary of what this part covers\", "
            f"\"key_points\": [\"...\", ... up to {max_key_points} items]}}\n\n"
            "For key_points: prioritize concrete action items, decisions made, important facts/numbers, "
            "problems raised, or learnings -- phrased as short standalone statements a reader could act "
            f"on. Skip filler, small talk, and restatements. It's fine to return fewer key_points, even "
            f"zero, if there genuinely aren't any. {_NO_MARKDOWN}\n\n"
            f"Transcript slice:\n{text}"
        )
    return (
        "You are summarizing a transcript for a written report. Respond with ONLY a JSON object "
        "(no markdown fences, no preamble) in this exact shape: "
        f"{{\"summary\": \"a concise {max_summary_sentences}-sentence paragraph\", "
        f"\"key_points\": [\"point 1\", ... up to {max_key_points} points]}}\n\n"
        f"{_NO_MARKDOWN}\n\n"
        f"Transcript:\n{text}"
    )


_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(\S.*\S|\S)\s*$")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")


def _strip_markdown(text: str) -> str:
    return _BOLD_RE.sub(lambda m: m.group(1) or m.group(2), text).strip(" *_")


def _salvage_from_prose(raw: str) -> SummaryResult:
    """The model ignored the JSON instruction and answered in prose/markdown
    instead -- common with smaller or general-purpose local models. Rather than
    dumping the whole reply (headings, numbered lists and all) into one
    "summary" blob, pull out any numbered/bulleted list as key_points and use
    the remaining prose as the summary."""
    items = []
    prose_lines = []
    for line in raw.splitlines():
        m = _LIST_ITEM_RE.match(line)
        if m:
            item = _strip_markdown(m.group(1))
            if item:
                items.append(item)
        else:
            prose_lines.append(line)
    prose = _strip_markdown("\n".join(prose_lines).strip())
    return {"summary": prose or _strip_markdown(raw), "key_points": items}


def _parse_llm_json(raw: str) -> SummaryResult:
    """Parse an LLM's reply into a ``SummaryResult``. Strips markdown fences and,
    if the model didn't return valid JSON at all (smaller local models are
    noticeably less reliable at this than GPT-4o-mini), salvages a
    numbered/bulleted list as key_points rather than losing the structure."""
    raw = raw.strip()
    raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not m:
            return _salvage_from_prose(raw)
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return _salvage_from_prose(raw)
    return {
        "summary": str(data.get("summary", "")).strip(),
        "key_points": [str(p).strip() for p in data.get("key_points", []) if str(p).strip()],
    }


class LocalTextRankSummarizer(Summarizer):
    def summarize(self, text, style="narrative", max_summary_sentences=5, max_key_points=8):
        sentences = split_sentences(text)
        if len(sentences) < MIN_SENTENCES_FOR_SUMMARY:
            return dict(_EMPTY)

        try:
            import networkx as nx
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
        except ImportError as e:  # pragma: no cover
            raise ImportError("scikit-learn and networkx are required for the local summarizer.") from e

        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = vectorizer.fit_transform(sentences)
        sim_matrix = cosine_similarity(tfidf)
        for i in range(len(sentences)):
            sim_matrix[i, i] = 0.0

        graph = nx.from_numpy_array(sim_matrix)
        try:
            scores = nx.pagerank(graph, max_iter=200)
        except Exception:
            scores = {i: float(sim_matrix[i].sum()) for i in range(len(sentences))}

        ranked = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
        n = len(sentences)
        summary_n = min(max_summary_sentences, max(1, n // 2))
        keypoint_n = min(max_key_points, max(1, n // 2))
        return {
            "summary": " ".join(sentences[i] for i in sorted(ranked[:summary_n])),
            "key_points": [sentences[i] for i in sorted(ranked[:keypoint_n])],
        }


class OpenAISummarizer(Summarizer):
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        if not api_key:
            raise ValueError("OpenAI API key is required for OpenAISummarizer.")
        self.api_key = api_key
        self.model = model

    def summarize(self, text, style="narrative", max_summary_sentences=5, max_key_points=8):
        from openai import OpenAI

        if not text.strip():
            return dict(_EMPTY)

        client = OpenAI(api_key=self.api_key)
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": _build_prompt(text, style, max_summary_sentences, max_key_points)}],
            temperature=0.3,
        )
        return _parse_llm_json(response.choices[0].message.content)


class ClaudeSummarizer(Summarizer):
    """Genuine synthesis via Anthropic's Claude API (``anthropic`` SDK).

    ``api_key=None`` lets the SDK resolve credentials itself -- the
    ``ANTHROPIC_API_KEY`` env var, ``ANTHROPIC_AUTH_TOKEN``, or an
    ``ant auth login`` profile -- so a missing env var doesn't by itself mean
    there are no credentials. Every failure (no credentials, network, a refusal,
    running out of tokens) raises; ``get_summarizer`` always wraps this in a
    ``FallbackSummarizer`` so one failed call degrades to local instead of
    sinking the run.

    Streams the request (``get_final_message()`` collects it) so a long
    transcript plus Claude's thinking can't run into an HTTP timeout.
    """

    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_CLAUDE_MODEL,
                 effort: str = DEFAULT_CLAUDE_EFFORT, max_tokens: int = 16000):
        self.api_key = api_key or None
        self.model = model
        self.effort = effort
        # Thinking tokens count against max_tokens, so leave generous headroom
        # over the few hundred tokens of JSON the summary itself needs.
        self.max_tokens = max_tokens
        self._client = None

    def _get_client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self.api_key) if self.api_key else anthropic.Anthropic()
        return self._client

    def summarize(self, text, style="narrative", max_summary_sentences=5, max_key_points=8):
        # Same guard as the local summarizer (see module docstring): too little
        # text to compress -- return empty rather than pay for a restatement.
        if len(split_sentences(text)) < MIN_SENTENCES_FOR_SUMMARY:
            return dict(_EMPTY)

        request = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": _SUMMARY_SCHEMA},
            },
            messages=[{"role": "user", "content": _build_prompt(
                text, style, max_summary_sentences, max_key_points, max_chars=None)}],
        )
        if self.model.startswith(_SERVER_FALLBACK_MODEL_PREFIXES):
            request.update(betas=[_SERVER_FALLBACK_BETA], fallbacks="default")

        with self._get_client().beta.messages.stream(**request) as stream:
            message = stream.get_final_message()

        if message.stop_reason == "refusal":
            category = getattr(message.stop_details, "category", None)
            raise RuntimeError(f"Claude declined to summarize this text (refusal category: {category})")
        if message.stop_reason == "max_tokens":
            raise RuntimeError(f"Claude ran out of tokens (max_tokens={self.max_tokens}) before finishing")
        raw = next((block.text for block in message.content if block.type == "text"), "")
        if not raw.strip():
            raise RuntimeError(f"Claude returned no text (model={self.model!r})")
        return _parse_llm_json(raw)


class OllamaSummarizer(Summarizer):
    """Genuine synthesis via a local LLM served by Ollama (https://ollama.com) --
    no API key, no internet, but Ollama must be installed, running (``ollama
    serve``, or the desktop app), and the model pulled (``ollama pull <model>``)
    first."""

    def __init__(self, model: str = DEFAULT_OLLAMA_MODEL, host: str = DEFAULT_OLLAMA_HOST,
                 timeout: float = 180.0):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def summarize(self, text, style="narrative", max_summary_sentences=5, max_key_points=8):
        import requests

        if not text.strip():
            return dict(_EMPTY)

        prompt = _build_prompt(text, style, max_summary_sentences, max_key_points)
        try:
            response = requests.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": 0.3},
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError(
                f"Could not reach Ollama at {self.host} -- is it running? (`ollama serve`)") from e
        except requests.exceptions.Timeout as e:
            raise RuntimeError(f"Ollama at {self.host} timed out after {self.timeout:.0f}s") from e

        data = response.json()
        content = (data.get("message") or {}).get("content", "")
        if not content.strip():
            raise RuntimeError(f"Ollama returned an empty response (model={self.model!r})")
        return _parse_llm_json(content)


class FallbackSummarizer(Summarizer):
    """Try ``primary``; any failure falls back to ``fallback`` -- per call, so a
    transient failure on one group doesn't sink the whole run."""

    def __init__(self, primary: Summarizer, fallback: Summarizer, label: str = "primary"):
        self._primary = primary
        self._fallback = fallback
        self._label = label

    def summarize(self, text, style="narrative", max_summary_sentences=5, max_key_points=8):
        try:
            return self._primary.summarize(text, style, max_summary_sentences, max_key_points)
        except Exception as e:
            logger.warning(f"{self._label} summarization failed ({e}); falling back to local summarizer.")
            return self._fallback.summarize(text, style, max_summary_sentences, max_key_points)


# Backwards-compatible alias for the old, OpenAI-specific fallback wrapper.
AutoSummarizer = FallbackSummarizer


def ollama_available(host: str = DEFAULT_OLLAMA_HOST, timeout: float = 1.5) -> bool:
    """Quick reachability probe -- used by front ends to show a live status hint
    before the user commits to running the whole pipeline."""
    try:
        import requests

        return requests.get(f"{host.rstrip('/')}/api/tags", timeout=timeout).status_code == 200
    except Exception:
        return False


def list_ollama_models(host: str = DEFAULT_OLLAMA_HOST, timeout: float = 2.0) -> list[str]:
    """Names of models already pulled locally, or ``[]`` if Ollama isn't
    reachable / has no models yet."""
    try:
        import requests

        response = requests.get(f"{host.rstrip('/')}/api/tags", timeout=timeout)
        response.raise_for_status()
        return [m["name"] for m in response.json().get("models", []) if m.get("name")]
    except Exception:
        return []


def get_summarizer(method: str = "auto", *, api_key: Optional[str] = None,
                   api_key_env: str = "OPENAI_API_KEY", openai_model: str = "gpt-4o-mini",
                   ollama_model: str = DEFAULT_OLLAMA_MODEL,
                   ollama_host: str = DEFAULT_OLLAMA_HOST,
                   anthropic_api_key: Optional[str] = None,
                   anthropic_api_key_env: str = "ANTHROPIC_API_KEY",
                   claude_model: str = DEFAULT_CLAUDE_MODEL) -> Summarizer:
    """Pick a summarizer. ``"openai"`` requires a key; ``"ollama"`` and
    ``"claude"`` degrade to local per-call on any failure; ``"auto"`` uses
    Claude when an Anthropic key is present, else OpenAI when an OpenAI key is
    present, else local (and degrades to local per-call on error). An explicit
    ``api_key`` / ``anthropic_api_key`` wins over its ``*_env`` variable."""
    local = LocalTextRankSummarizer()
    api_key = api_key or os.environ.get(api_key_env, "")
    anthropic_api_key = anthropic_api_key or os.environ.get(anthropic_api_key_env, "")

    def claude() -> Summarizer:
        return FallbackSummarizer(
            ClaudeSummarizer(api_key=anthropic_api_key or None, model=claude_model), local, label="Claude")

    if method == "local":
        return local
    if method == "openai":
        if not api_key:
            logger.warning(f"summarization method=openai but {api_key_env} is unset; using local.")
            return local
        return OpenAISummarizer(api_key=api_key, model=openai_model)
    if method == "ollama":
        return FallbackSummarizer(OllamaSummarizer(model=ollama_model, host=ollama_host), local, label="Ollama")
    if method == "claude":
        if not anthropic_api_key:
            # Not fatal: the SDK also reads ANTHROPIC_AUTH_TOKEN and `ant auth
            # login` profiles. If none exist, each call falls back to local.
            logger.info(f"summarization method=claude and {anthropic_api_key_env} is unset; relying on "
                        "other Anthropic credentials if present, else falling back to local.")
        return claude()
    # auto
    if anthropic_api_key:
        return claude()
    if api_key:
        return FallbackSummarizer(OpenAISummarizer(api_key=api_key, model=openai_model), local, label="OpenAI")
    return local


def summarize_group(group: dict, summarizer: Summarizer, style: str = "action_items",
                    max_summary_sentences: int = 3, max_key_points: int = 6) -> SummaryResult:
    text = " ".join(seg["text"].strip() for seg in group["segments"] if seg["text"].strip())
    return summarizer.summarize(text, style=style, max_summary_sentences=max_summary_sentences,
                                max_key_points=max_key_points)
