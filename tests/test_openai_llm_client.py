from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.llm.client import OpenAIChatClient


class FakeCompletions:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


class FakeOpenAI:
    def __init__(self, response):
        self.chat = SimpleNamespace(completions=FakeCompletions(response))


def test_openai_adapter_normalizes_content_and_usage():
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"status":"ok"}'))],
        model="fake-openai-model",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4),
    )
    fake = FakeOpenAI(response)
    client = OpenAIChatClient(model="configured-model", client=fake)

    completion = client.complete(
        messages=[{"role": "user", "content": "hello"}],
        response_format={"type": "json_object"},
        temperature=0.0,
    )

    assert completion.content == '{"status":"ok"}'
    assert completion.model == "fake-openai-model"
    assert completion.usage.prompt_tokens == 10
    assert completion.usage.completion_tokens == 4
    assert fake.chat.completions.kwargs["model"] == "configured-model"
    assert fake.chat.completions.kwargs["max_completion_tokens"] == 1200
    assert "max_tokens" not in fake.chat.completions.kwargs


def test_openai_adapter_requires_key_when_no_client_is_injected(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIChatClient()


def test_openai_adapter_rejects_empty_provider_response():
    response = SimpleNamespace(choices=[], model="fake", usage=None)
    client = OpenAIChatClient(client=FakeOpenAI(response))
    with pytest.raises(RuntimeError, match="no completion choices"):
        client.complete(messages=[], response_format={"type": "json_object"})


def test_openai_adapter_rejects_empty_message_content():
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="  "))],
        model="fake",
        usage=None,
    )
    client = OpenAIChatClient(client=FakeOpenAI(response))
    with pytest.raises(RuntimeError, match="empty or non-text"):
        client.complete(messages=[], response_format={"type": "json_object"})


def test_llm_usage_rejects_negative_boolean_and_non_integer_counts():
    from src.llm.client import LLMUsage

    for kwargs in (
        {"prompt_tokens": -1},
        {"prompt_tokens": True},
        {"completion_tokens": 1.5},
    ):
        with pytest.raises(ValueError, match="non-negative integer"):
            LLMUsage(**kwargs)


def test_openai_adapter_rejects_invalid_timeout_and_output_token_limit():
    with pytest.raises(ValueError, match="finite positive number"):
        OpenAIChatClient(timeout_seconds=float("inf"), client=FakeOpenAI(None))
    with pytest.raises(ValueError, match="positive integer"):
        OpenAIChatClient(max_output_tokens=10.5, client=FakeOpenAI(None))
