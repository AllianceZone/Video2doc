"""Summarization: a small ``Summarizer`` interface with three implementations.

  - ``LocalTextRankSummarizer`` -- TF-IDF + cosine + PageRank over sentences.
    No API key, no internet. Can only *select* existing sentences.
  - ``OpenAISummarizer`` -- genuine synthesis / paraphrase via a chat model.
  - ``AutoSummarizer`` -- OpenAI when a key is available, falling back to local
    on any error, per call.

IMPORTANT: summarizing a tiny amount of text has nothing to compress -- every
implementation returns an EMPTY summary below ``MIN_SENTENCES_FOR_SUMMARY``
rather than parroting the input back. Callers group enough transcript together
first. Never hard-fail on missing AI config -- degrade to local.

Kept in lockstep with ``video2doc/src/summarizer.py``.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from typing import TypedDict

from .log import get_logger
from .transcribe import split_sentences

logger = get_logger("summarize")

# Below this many sentences there usually isn't enough material to compress into
# something meaningfully shorter -- return empty rather than restate it.
MIN_SENTENCES_FOR_SUMMARY = 4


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

        if style == "action_items":
            prompt = (
                "You are extracting the substance from a slice of a meeting/video transcript -- "
                "not just restating what was said, but identifying what actually matters. "
                "Respond with ONLY a JSON object (no markdown fences, no preamble) in this exact "
                f"shape: {{\"summary\": \"1-2 sentence plain-language summary of what this part covers\", "
                f"\"key_points\": [\"...\", ... up to {max_key_points} items]}}\n\n"
                "For key_points: prioritize concrete action items, decisions made, important facts/numbers, "
                "problems raised, or learnings -- phrased as short standalone statements a reader could act "
                "on. Skip filler, small talk, and restatements. It's fine to return fewer key_points, even "
                "zero, if there genuinely aren't any.\n\n"
                f"Transcript slice:\n{text[:60000]}"
            )
        else:
            prompt = (
                "You are summarizing a transcript for a written report. Respond with ONLY a JSON object "
                "(no markdown fences, no preamble) in this exact shape: "
                f"{{\"summary\": \"a concise {max_summary_sentences}-sentence paragraph\", "
                f"\"key_points\": [\"point 1\", ... up to {max_key_points} points]}}\n\n"
                f"Transcript:\n{text[:60000]}"
            )

        client = OpenAI(api_key=self.api_key)
        response = client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}], temperature=0.3,
        )
        raw = re.sub(r"^```(json)?|```$", "", response.choices[0].message.content.strip(),
                     flags=re.MULTILINE).strip()
        data = json.loads(raw)
        return {
            "summary": data.get("summary", "").strip(),
            "key_points": [str(p).strip() for p in data.get("key_points", []) if str(p).strip()],
        }


class AutoSummarizer(Summarizer):
    """OpenAI if configured, falling back to local on any failure -- per call, so
    a transient API error on one group doesn't sink the whole run."""

    def __init__(self, openai: OpenAISummarizer, local: LocalTextRankSummarizer):
        self._openai = openai
        self._local = local

    def summarize(self, text, style="narrative", max_summary_sentences=5, max_key_points=8):
        try:
            return self._openai.summarize(text, style, max_summary_sentences, max_key_points)
        except Exception as e:
            logger.warning(f"OpenAI summarization failed ({e}); falling back to local summarizer.")
            return self._local.summarize(text, style, max_summary_sentences, max_key_points)


def get_summarizer(method: str = "auto", *, api_key: str | None = None,
                   api_key_env: str = "OPENAI_API_KEY",
                   openai_model: str = "gpt-4o-mini") -> Summarizer:
    """Pick a summarizer. ``"openai"`` requires a key; ``"auto"`` uses it when
    present and otherwise (or on error) degrades to local. An explicit
    ``api_key`` wins over the ``api_key_env`` environment variable."""
    local = LocalTextRankSummarizer()
    api_key = api_key or os.environ.get(api_key_env, "")

    if method == "local":
        return local
    if method == "openai":
        if not api_key:
            logger.warning(f"summarization method=openai but {api_key_env} is unset; using local.")
            return local
        return OpenAISummarizer(api_key=api_key, model=openai_model)
    # auto
    if api_key:
        return AutoSummarizer(OpenAISummarizer(api_key=api_key, model=openai_model), local)
    return local


def summarize_group(group: dict, summarizer: Summarizer, style: str = "action_items",
                    max_summary_sentences: int = 3, max_key_points: int = 6) -> SummaryResult:
    text = " ".join(seg["text"].strip() for seg in group["segments"] if seg["text"].strip())
    return summarizer.summarize(text, style=style, max_summary_sentences=max_summary_sentences,
                                max_key_points=max_key_points)
