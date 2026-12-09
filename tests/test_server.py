"""Tests for optional FastAPI HTTP server and runtime module endpoints."""

from fastapi.testclient import TestClient

from lightai.ai import LightAI
from lightai.backends import MockBackend
from lightai.manager import ModuleManager
from lightai.module import ModelModule
from lightai.server import create_app
from lightai.thread import Stage


def _make_test_client() -> TestClient:
    mgr = ModuleManager()
    mgr._modules["proc"] = ModelModule(
        id="proc",
        name="Processor",
        stage=Stage.PROCESS,
        backend=MockBackend("initial answer"),
        priority=10,
    )
    mgr._modules["voice"] = ModelModule(
        id="voice",
        name="Voice",
        stage=Stage.MOVE,
        backend=MockBackend("spoken: initial answer"),
    )
    ai = LightAI(manager=mgr, name="test-body")
    return TestClient(create_app(ai))


def test_server_health_modules_and_chat() -> None:
    client = _make_test_client()

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    mods = client.get("/v1/modules").json()
    assert len(mods["process"]) == 1
    assert len(mods["move"]) == 1

    chat = client.post(
        "/v1/chat/completions",
        json={"model": "test-body", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert chat.status_code == 200
    assert chat.json()["choices"][0]["message"]["content"] == "spoken: initial answer"


def test_server_runtime_swap_and_toggle() -> None:
    client = _make_test_client()

    # Disable voice module at runtime
    toggle = client.post("/v1/modules/voice/toggle", json={"enabled": False})
    assert toggle.status_code == 200
    assert toggle.json()["enabled"] is False

    # Swap proc module at runtime
    swap = client.put(
        "/v1/modules/proc",
        json={"adapter": "mock", "mock_response": "swapped answer"},
    )
    assert swap.status_code == 200

    # Chat should now return swapped answer directly without voice wrapper
    chat = client.post(
        "/v1/chat/completions",
        json={"model": "test-body", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert chat.status_code == 200
    assert chat.json()["choices"][0]["message"]["content"] == "swapped answer"
