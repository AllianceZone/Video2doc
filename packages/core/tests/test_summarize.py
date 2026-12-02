"""Unit tests for the Ollama- and Claude-backed summarizers and the shared
JSON-parsing / fallback machinery. No real Ollama server or Anthropic API is
required -- ``requests`` and the Anthropic client are mocked."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from v2d_core.summarize import (
    DEFAULT_CLAUDE_MODEL,
    MIN_SENTENCES_FOR_SUMMARY,
    ClaudeSummarizer,
    FallbackSummarizer,
    LocalTextRankSummarizer,
    OllamaSummarizer,
    OpenAISummarizer,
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


# ---- Claude ------------------------------------------------------------------

def _claude_message(text: str = "", stop_reason: str = "end_turn", category=None):
    """A stand-in for the SDK's final message: a (blank) thinking block, then
    the text block structured outputs put the JSON in."""
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category=category) if stop_reason == "refusal" else None,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
    )


def _fake_claude_client(message):
    """Client whose ``beta.messages.stream(**kw)`` context manager yields a
    stream with ``get_final_message() -> message``; records the kwargs."""
    client = MagicMock()
    stream = MagicMock()
    stream.get_final_message.return_value = message
    client.beta.messages.stream.return_value.__enter__.return_value = stream
    return client


def _claude(model=DEFAULT_CLAUDE_MODEL, message=None):
    summarizer = ClaudeSummarizer(api_key="sk-test", model=model)
    summarizer._client = _fake_claude_client(message or _claude_message(
        '{"summary": "Budget discussed.", "key_points": ["Q3 budget approved"]}'))
    return summarizer


def test_claude_summarizer_success_and_request_shape():
    summarizer = _claude()
    result = summarizer.summarize(LONG_TEXT, style="action_items", max_key_points=6)
    assert result == {"summary": "Budget discussed.", "key_points": ["Q3 budget approved"]}

    kw = summarizer._client.beta.messages.stream.call_args.kwargs
    assert kw["model"] == "claude-opus-5-5"
    # structured output enforces the {"summary", "key_points"} shape
    fmt = kw["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["schema"]["required"] == ["summary", "key_points"]
    assert kw["output_config"]["effort"] == "medium"
    # Opus 5.5 gets the server-side refusal fallback
    assert kw["fallbacks"] == "default"
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert "up to 6 items" in kw["messages"][0]["content"]


def test_claude_summarizer_sends_whole_text_no_60k_cap():
    long_text = " ".join(f"Sentence {i} talks about the roadmap in detail." for i in range(3000))
    assert len(long_text) > 60000
    summarizer = _claude()
    summarizer.summarize(long_text)
    prompt = summarizer._client.beta.messages.stream.call_args.kwargs["messages"][0]["content"]
    assert long_text in prompt


def test_claude_haiku_gets_no_server_fallback_param():
    summarizer = _claude(model="claude-haiku-5-5")
    summarizer.summarize(LONG_TEXT)
    kw = summarizer._client.beta.messages.stream.call_args.kwargs
    assert "fallbacks" not in kw and "betas" not in kw


def test_claude_summarizer_short_text_skips_api_call():
    summarizer = _claude()
    assert summarizer.summarize("Too short. Only two.") == {"summary": "", "key_points": []}
    summarizer._client.beta.messages.stream.assert_not_called()


@pytest.mark.parametrize("message, match", [
    (_claude_message(stop_reason="refusal", category="cyber"), "declined.*cyber"),
    (_claude_message('{"summary": "trunc', stop_reason="max_tokens"), "ran out of tokens"),
    (_claude_message(""), "no text"),
])
def test_claude_summarizer_raises_on_unusable_response(message, match):
    with pytest.raises(RuntimeError, match=match):
        _claude(message=message).summarize(LONG_TEXT)


def test_claude_refusal_falls_back_to_local():
    claude = _claude(message=_claude_message(stop_reason="refusal", category="general_harms"))
    result = FallbackSummarizer(claude, LocalTextRankSummarizer(), label="Claude").summarize(LONG_TEXT)
    assert result["summary"]  # the local extractive summary, not a crash


def test_get_summarizer_claude_is_always_wrapped_in_fallback(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    summarizer = get_summarizer("claude", claude_model="claude-sonnet-5-5")
    assert isinstance(summarizer, FallbackSummarizer)
    assert isinstance(summarizer._primary, ClaudeSummarizer)
    assert summarizer._primary.model == "claude-sonnet-5-5"


def test_get_summarizer_auto_prefers_claude_then_openai_then_local(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    assert isinstance(get_summarizer("auto")._primary, ClaudeSummarizer)

    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert isinstance(get_summarizer("auto")._primary, OpenAISummarizer)

    monkeypatch.delenv("OPENAI_API_KEY")
    assert isinstance(get_summarizer("auto"), LocalTextRankSummarizer)


def test_get_summarizer_explicit_anthropic_key_wins_over_env(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    summarizer = get_summarizer("auto", anthropic_api_key="sk-explicit")
    assert isinstance(summarizer._primary, ClaudeSummarizer)
    assert summarizer._primary.api_key == "sk-explicit"
