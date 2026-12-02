"""Response-shape tests for the local Ollama client."""

from __future__ import annotations

import json

import pytest

from honest_quant.run import OllamaClient


class _FakeResponse:
    def __init__(self, payload: object) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


def _respond_with(monkeypatch: pytest.MonkeyPatch, payload: object) -> None:
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda _request, timeout=None: _FakeResponse(payload),
    )


def test_ollama_client_returns_text_content(monkeypatch: pytest.MonkeyPatch) -> None:
    _respond_with(
        monkeypatch,
        {"message": {"content": "Answer: C\nConfidence: 80"}},
    )

    result = OllamaClient(retries=1)("model", "system", "prompt")

    assert result == "Answer: C\nConfidence: 80"


def test_ollama_client_rejects_non_object_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _respond_with(monkeypatch, [])

    with pytest.raises(
        ValueError,
        match=r"invalid ollama response: response must be an object",
    ):
        OllamaClient(retries=1)("model", "system", "prompt")


@pytest.mark.parametrize("payload", [{}, {"message": []}])
def test_ollama_client_rejects_missing_or_non_object_message(
    monkeypatch: pytest.MonkeyPatch,
    payload: object,
) -> None:
    _respond_with(monkeypatch, payload)

    with pytest.raises(
        ValueError,
        match=r"invalid ollama response: 'message' must be an object",
    ):
        OllamaClient(retries=1)("model", "system", "prompt")


@pytest.mark.parametrize(
    "message",
    [{}, {"content": None}, {"content": []}],
)
def test_ollama_client_rejects_missing_or_non_text_content(
    monkeypatch: pytest.MonkeyPatch,
    message: object,
) -> None:
    _respond_with(monkeypatch, {"message": message})

    with pytest.raises(
        ValueError,
        match=r"invalid ollama response: 'message\.content' must be a string",
    ):
        OllamaClient(retries=1)("model", "system", "prompt")
