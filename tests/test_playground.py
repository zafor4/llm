"""Try playground guarantees: testing a model never changes the active model, and raw mode is literal."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.api.main import app
from src.api.routers import chat as chat_mod
from src.hub import runtime


def test_testing_a_model_does_not_switch_the_active_one(monkeypatch):
    seen = {}
    fake_slot = SimpleNamespace(provider="ollama", model_id="other", host="h", origin="o")

    def fake_load(model_id, activate=True):
        seen["activate"] = activate
        return fake_slot

    monkeypatch.setattr(runtime, "get_slot", lambda model_id=None: None)
    monkeypatch.setattr(runtime, "load_model", fake_load)
    monkeypatch.setattr(runtime, "ollama_generate", lambda *a, **k: "done")
    monkeypatch.setattr(runtime, "set_active", lambda model_id: seen.setdefault("set_active", model_id))
    monkeypatch.setattr(runtime, "_ACTIVE_ID", "the-one-in-use")

    out = runtime.generate_text("hello", model_id="other")

    assert out["text"] == "done"
    assert seen["activate"] is False
    assert "set_active" not in seen


def test_raw_mode_sends_the_text_unchanged(monkeypatch):
    seen = {}

    def fake_generate(prompt, **kwargs):
        seen["prompt"] = prompt
        seen["model_id"] = kwargs.get("model_id")
        return {"text": " more", "model": "m", "provider": "local", "latency_sec": 0.1, "tokens_requested": 8}

    monkeypatch.setattr(chat_mod, "generate_text", fake_generate)
    client = TestClient(app)
    res = client.post(
        "/api/chat",
        json={"message": "Once upon", "model": "m", "raw": True, "history": [{"role": "user", "content": "x"}]},
    )

    assert res.status_code == 200
    assert seen["prompt"] == "Once upon"
    assert seen["model_id"] == "m"
