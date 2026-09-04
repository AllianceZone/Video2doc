"""Unit tests for the Ollama-backed summarizer and the shared JSON-parsing /
fallback machinery. No real Ollama server is required -- ``requests`` is mocked."""

import json
from unittest.mock import MagicMock, patch

import pytest

from v2d_core.summarize import (
    MIN_SENTENCES_FOR_SUMMARY,
    FallbackSummarizer,
    LocalTextRankSummarizer,
    OllamaSummarizer,
    _parse_llm_json,
    get_summarizer,
    list_ollama_models,
    ollama_available,
)

LONG_TEXT = " ".join(f"This is sentence number {i} about the quarterly budget." for i in range(10))


def _fake_response(payload: dict, status: int = 200):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = payload
    resp.raise_for_status.side_effect = None
    return resp


def test_parse_llm_json_plain():
    assert _parse_llm_json('{"summary": "hi", "key_points": ["a", "b"]}') == \
        {"summary": "hi", "key_points": ["a", "b"]}


def test_parse_llm_json_strips_markdown_fence():
    raw = '```json\n{"summary": "hi", "key_points": []}\n```'
    assert _parse_llm_json(raw) == {"summary": "hi", "key_points": []}


def test_parse_llm_json_extracts_embedded_object():
    raw = 'Sure, here you go:\n{"summary": "hi", "key_points": ["x"]}\nHope that helps!'
    assert _parse_llm_json(raw) == {"summary": "hi", "key_points": ["x"]}


def test_parse_llm_json_falls_back_to_plain_text():
    """Smaller local models are less reliable at strict JSON -- don't crash,
    treat the whole reply as the summary."""
    raw = "This meeting covered the budget and next steps."
    assert _parse_llm_json(raw) == {"summary": raw, "key_points": []}


def test_parse_llm_json_salvages_markdown_numbered_list():
    """A general-purpose local model (e.g. llama3.1) ignoring the JSON
    instruction and answering with prose + a markdown numbered list -- observed
    in practice -- should still yield real key_points, not an empty list."""
    raw = (
        "Here's a summary of the training session:\n\n"
        "1. **Material Management**: covered receipt and issue analysis.\n"
        "2. **Stock Reports**: covered stock register reports.\n"
        "3. **Notifications**: triggered when quantity drops.\n"
    )
    result = _parse_llm_json(raw)
    assert result["key_points"] == [
        "Material Management: covered receipt and issue analysis.",
        "Stock Reports: covered stock register reports.",
        "Notifications: triggered when quantity drops.",
    ]
    assert "Here's a summary" in result["summary"]
    assert "**" not in result["summary"] and "**" not in "".join(result["key_points"])


def test_parse_llm_json_salvages_dash_bullets():
    raw = "Overview text.\n- First point\n- Second point\n"
    result = _parse_llm_json(raw)
    assert result["key_points"] == ["First point", "Second point"]
    assert result["summary"] == "Overview text."


def test_ollama_summarizer_success():
    with patch("requests.post", return_value=_fake_response(
            {"message": {"content": '{"summary": "Budget discussed.", "key_points": ["Q3 budget approved"]}'}})):
        result = OllamaSummarizer(model="qwen2.5:3b").summarize(LONG_TEXT, style="action_items")
    assert result["summary"] == "Budget discussed."
    assert result["key_points"] == ["Q3 budget approved"]


def test_ollama_summarizer_empty_text_short_circuits():
    result = OllamaSummarizer().summarize("   ")
    assert result == {"summary": "", "key_points": []}


def test_ollama_summarizer_connection_error_raises():
    import requests

    with patch("requests.post", side_effect=requests.exceptions.ConnectionError("refused")):
        with pytest.raises(RuntimeError, match="Could not reach Ollama"):
            OllamaSummarizer().summarize(LONG_TEXT)


def test_get_summarizer_ollama_falls_back_to_local_when_unreachable():
    import requests

    summarizer = get_summarizer("ollama", ollama_model="qwen2.5:3b")
    assert isinstance(summarizer, FallbackSummarizer)
    with patch("requests.post", side_effect=requests.exceptions.ConnectionError("refused")):
        result = summarizer.summarize(LONG_TEXT, style="narrative", max_summary_sentences=3, max_key_points=5)
    # falls back to the local extractive summarizer -- still returns a result, doesn't raise
    assert isinstance(result["summary"], str)


def test_get_summarizer_local():
    assert isinstance(get_summarizer("local"), LocalTextRankSummarizer)


def test_get_summarizer_openai_without_key_falls_back_to_local(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert isinstance(get_summarizer("openai"), LocalTextRankSummarizer)


def test_ollama_available_true_and_false():
    with patch("requests.get", return_value=_fake_response({})):
        assert ollama_available() is True
    with patch("requests.get", side_effect=ConnectionError("refused")):
        assert ollama_available() is False


def test_list_ollama_models():
    with patch("requests.get", return_value=_fake_response(
            {"models": [{"name": "qwen2.5:3b"}, {"name": "llama3.2:3b"}]})):
        assert list_ollama_models() == ["qwen2.5:3b", "llama3.2:3b"]
    with patch("requests.get", side_effect=ConnectionError("refused")):
        assert list_ollama_models() == []


def test_min_sentences_guard_still_applies_to_local():
    result = LocalTextRankSummarizer().summarize("Only one short sentence here.")
    assert result == {"summary": "", "key_points": []}
    assert MIN_SENTENCES_FOR_SUMMARY == 4
