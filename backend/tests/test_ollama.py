from __future__ import annotations

from typing import Any

from app.ai.ollama import OllamaClient


class _FakeResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return {"response": '{"action":"ESCALATE"}', "prompt_eval_count": 3, "eval_count": 2}


def test_generation_disables_qwen_thinking_mode(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    def fake_post(*args: Any, **kwargs: Any) -> _FakeResponse:
        captured.update(kwargs["json"])
        return _FakeResponse()

    monkeypatch.setattr("app.ai.ollama.httpx.post", fake_post)

    generation = OllamaClient("http://ollama.test", "qwen3:8b").generate_json("질문")

    assert generation.text == '{"action":"ESCALATE"}'
    assert captured["model"] == "qwen3:8b"
    assert captured["think"] is False
    assert captured["format"] == "json"
    assert captured["options"] == {"temperature": 0}
