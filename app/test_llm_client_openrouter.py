"""Tests for the OpenRouter client: models that think before they answer."""

import pytest

import app.llm_client as client


class FakeResponse:
    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def reply(content, finish_reason="stop"):
    return FakeResponse({
        "model": "test/model:free",
        "choices": [{
            "finish_reason": finish_reason,
            "message": {"role": "assistant", "content": content,
                        "reasoning": "long hidden thinking ..."},
        }],
    })


@pytest.fixture(autouse=True)
def openrouter_settings(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "test/model:free")
    monkeypatch.delenv("OPENROUTER_REASONING_EFFORT", raising=False)


def install(monkeypatch, responses):
    calls = []
    queue = iter(responses)

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json)
        return next(queue)

    monkeypatch.setattr(client.requests, "post", fake_post)
    return calls


def test_normal_answer_needs_one_call_and_a_roomy_token_limit(monkeypatch):
    calls = install(monkeypatch, [reply("Hello there.")])

    assert client.generate_text("Hi", max_tokens=300) == "Hello there."
    assert len(calls) == 1
    assert calls[0]["max_tokens"] >= 2000


def test_a_larger_requested_limit_is_kept(monkeypatch):
    calls = install(monkeypatch, [reply("ok")])

    client.generate_text("Hi", max_tokens=5000)

    assert calls[0]["max_tokens"] == 5000


def test_models_are_asked_to_think_briefly_by_default(monkeypatch):
    calls = install(monkeypatch, [reply("ok")])

    client.generate_text("Hi")

    assert calls[0]["reasoning"] == {"effort": "low"}


def test_reasoning_setting_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("OPENROUTER_REASONING_EFFORT", "off")
    calls = install(monkeypatch, [reply("ok")])

    client.generate_text("Hi")

    assert "reasoning" not in calls[0]


def test_a_model_that_rejects_the_setting_is_asked_again_without_it(monkeypatch):
    calls = install(monkeypatch, [FakeResponse({}, status_code=400), reply("ok")])

    assert client.generate_text("Hi") == "ok"
    assert "reasoning" in calls[0]
    assert "reasoning" not in calls[1]


def test_empty_answer_after_thinking_is_retried_with_a_bigger_limit(monkeypatch):
    calls = install(monkeypatch, [reply(None, "length"), reply("The answer.")])

    assert client.generate_text("Hi", max_tokens=1500) == "The answer."
    assert len(calls) == 2
    assert calls[1]["max_tokens"] > calls[0]["max_tokens"]
    assert calls[1]["max_tokens"] >= 6000


def test_error_message_is_short_and_does_not_dump_the_response(monkeypatch):
    install(monkeypatch, [reply(None, "length"), reply(None, "length")])

    with pytest.raises(ValueError) as error:
        client.generate_text("Hi", max_tokens=1500)

    message = str(error.value)
    assert "ran out of output tokens" in message
    assert "reasoning" not in message
    assert "choices" not in message
    assert len(message) < 300


def test_empty_answer_without_length_stop_is_not_retried(monkeypatch):
    calls = install(monkeypatch, [reply("", "stop")])

    with pytest.raises(ValueError):
        client.generate_text("Hi")

    assert len(calls) == 1
