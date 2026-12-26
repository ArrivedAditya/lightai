"""Tests for the built-in Python sidecar adapters.

Run from the repository root with:

    python -m pytest sidecar/tests
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lightai_sidecar.adapters.cactus import RESPOND_TOOL, CactusAdapter  # noqa: E402
from lightai_sidecar.adapters.paradee import ParadeeAdapter  # noqa: E402
from lightai_sidecar.adapters.rwkv import RwkvAdapter  # noqa: E402
from lightai_sidecar.protocol import Session, build_adapter  # noqa: E402


class FakeOpenAiServer:
    """Minimal OpenAI-compatible server for the RWKV adapter tests."""

    def __init__(self, models: list[str] | None = None) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.models = models or ["rwkv7-g1m"]
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _json(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.rstrip("/") == "/v1/models":
                    self._json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {"id": model, "object": "model"}
                                for model in outer.models
                            ],
                        },
                    )
                else:
                    self._json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                outer.requests.append((self.path, body))
                if self.path.rstrip("/") != "/v1/chat/completions":
                    self._json(404, {"error": {"message": "not found"}})
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                chunks = [
                    {"role": "assistant", "reasoning_content": "quick "},
                    {"reasoning_content": "thought"},
                    {"role": "assistant", "content": "Hello "},
                    {"content": "from RWKV G1m."},
                ]
                for index, delta in enumerate(chunks):
                    payload: dict[str, Any] = {
                        "id": "chatcmpl-1",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": body.get("model", "rwkv7-g1m"),
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": None,
                            }
                        ],
                    }
                    if index == len(chunks) - 1:
                        payload["usage"] = {
                            "prompt_tokens": 7,
                            "completion_tokens": 5,
                            "total_tokens": 12,
                        }
                    self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


@pytest.fixture()
def fake_openai(monkeypatch: pytest.MonkeyPatch):
    for variable in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(variable, raising=False)
    server = FakeOpenAiServer()
    try:
        yield server
    finally:
        server.close()


def test_build_adapter_selects_presets() -> None:
    assert isinstance(build_adapter({"kind": "rwkv_sidecar"}), RwkvAdapter)
    assert isinstance(build_adapter({"entrypoint": "rwkv"}), RwkvAdapter)
    assert isinstance(build_adapter({"module": "lightai_sidecar.adapters.rwkv"}), RwkvAdapter)
    assert isinstance(build_adapter({"kind": "cactus_sidecar"}), CactusAdapter)
    assert isinstance(build_adapter({"entrypoint": "cactus"}), CactusAdapter)
    assert isinstance(build_adapter({"kind": "paradee_sidecar"}), ParadeeAdapter)
    assert isinstance(build_adapter({"entrypoint": "paradee"}), ParadeeAdapter)
    assert isinstance(build_adapter({"module": "lightai_sidecar.adapters.paradee"}), ParadeeAdapter)


def test_session_initialize_reports_rwkv_adapter() -> None:
    session = Session()
    info = session.initialize(
        {
            "protocol": 1,
            "config": {
                "kind": "rwkv_sidecar",
                "base_url": "http://localhost:8081",
                "model": "rwkv7-g1m",
                "reasoning_effort": "low",
            },
        }
    )
    assert info["adapter"] == "rwkv"
    assert session.adapter.base_url == "http://localhost:8081/v1"
    assert session.adapter.reasoning_effort == "low"


def test_rwkv_normalizes_base_url() -> None:
    assert (
        RwkvAdapter({"base_url": "http://localhost:8081/"}).base_url
        == "http://localhost:8081/v1"
    )
    assert (
        RwkvAdapter({"base_url": "http://localhost:8081/v1/"}).base_url
        == "http://localhost:8081/v1"
    )


def test_rwkv_streams_with_low_reasoning(fake_openai: FakeOpenAiServer) -> None:
    adapter = RwkvAdapter(
        {
            "base_url": fake_openai.base_url,
            "model": "rwkv7-g1m",
            "reasoning_effort": " LOW ",
            "thinking": True,
            "reasoning_budget": 128,
            "max_new_tokens": 64,
        }
    )
    deltas: list[str] = []
    result = adapter.generate(
        [{"role": "user", "content": "Say hello"}],
        {
            "temperature": 0.2,
            "max_tokens": 32,
            "top_p": 0.9,
            "system_prompt": "Answer briefly.",
        },
        deltas.append,
    )

    assert result["content"] == "Hello from RWKV G1m."
    assert deltas == ["Hello ", "from RWKV G1m."]
    assert result["usage"] == {"tokens_in": 7, "tokens_out": 5}
    assert result["metadata"]["adapter"] == "rwkv"
    assert result["metadata"]["reasoning_effort"] == "low"
    assert result["metadata"]["reasoning_content"] == "quick thought"
    assert result["metadata"]["base_url"] == f"{fake_openai.base_url}/v1"

    path, body = fake_openai.requests[-1]
    assert path == "/v1/chat/completions"
    assert body["model"] == "rwkv7-g1m"
    assert body["stream"] is True
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 32
    assert body["top_p"] == 0.9
    assert body["reasoning_effort"] == "low"
    assert body["thinking"] is True
    assert body["reasoning_budget"] == 128
    assert body["chat_template_kwargs"] == {
        "thinking": True,
        "enable_thinking": True,
    }
    assert body["messages"] == [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "Say hello"},
    ]
    assert adapter.health() == (
        "healthy",
        f"{fake_openai.base_url}/v1 model=rwkv7-g1m",
    )


def test_rwkv_health_reports_server_model_name() -> None:
    server = FakeOpenAiServer(models=["rwkv-g1m-server"])
    try:
        session = Session()
        session.initialize(
            {
                "protocol": 1,
                "config": {
                    "kind": "rwkv_sidecar",
                    "base_url": server.base_url,
                    "model": "rwkv7-g1m",
                    "reasoning_effort": "low",
                },
            }
        )
        health = session.health()
        assert health["status"] == "healthy"
        assert health["model"] == "rwkv-g1m-server"
        assert "model=rwkv-g1m-server" in health["detail"]
        assert session.adapter.resolved_model == "rwkv-g1m-server"
    finally:
        server.close()


def test_rwkv_health_prefers_configured_model_when_listed() -> None:
    server = FakeOpenAiServer(models=["other-model", "rwkv7-g1m"])
    try:
        adapter = RwkvAdapter(
            {"base_url": server.base_url, "model": "rwkv7-g1m"}
        )
        status, detail = adapter.health()
        assert status == "healthy"
        assert detail == f"{server.base_url}/v1 model=rwkv7-g1m"
        assert adapter.resolved_model == "rwkv7-g1m"
    finally:
        server.close()


def test_rwkv_reports_missing_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = RwkvAdapter({"base_url": "http://127.0.0.1:1"})

    def missing(name: str) -> Any:
        if name == "openai":
            raise ImportError("not installed")
        raise AssertionError(name)

    monkeypatch.setattr("lightai_sidecar.adapters.rwkv.importlib.import_module", missing)
    status, detail = adapter.health()
    assert status == "unreachable"
    assert "openai is not installed" in detail
    with pytest.raises(RuntimeError, match="openai is not installed"):
        adapter.generate([{"role": "user", "content": "hi"}], {}, lambda _: None)


class FakeCactusAgent:
    instances: list["FakeCactusAgent"] = []
    raw_result: Any = {"content": "needle answer", "function_calls": []}

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.complete_calls: list[tuple[str, int]] = []
        self.run_calls: list[tuple[str, int]] = []
        self.closed = False
        FakeCactusAgent.instances.append(self)

    def complete(self, query: str, max_new_tokens: int) -> Any:
        self.complete_calls.append((query, max_new_tokens))
        return FakeCactusAgent.raw_result

    def run(self, query: str, max_new_tokens: int) -> Any:
        self.run_calls.append((query, max_new_tokens))
        return FakeCactusAgent.raw_result

    def close(self) -> None:
        self.closed = True


@pytest.fixture()
def fake_cactus(monkeypatch: pytest.MonkeyPatch):
    import types

    FakeCactusAgent.instances = []
    FakeCactusAgent.raw_result = {"content": "needle answer", "function_calls": []}
    module = types.SimpleNamespace(
        Cactus=FakeCactusAgent,
        Needle=FakeCactusAgent,
    )
    monkeypatch.setitem(sys.modules, "cactus", module)
    return module


def test_cactus_complete_extracts_content_and_reuses_agent(
    fake_cactus: Any,
) -> None:
    del fake_cactus
    adapter = CactusAdapter(
        {
            "cactus_weights": "needle3.cact",
            "cactus_mode": "complete",
            "max_new_tokens": 256,
        }
    )
    emitted: list[str] = []
    result = adapter.generate(
        [{"role": "user", "content": "Find the intent"}],
        {"system_prompt": "Extract JSON."},
        emitted.append,
    )
    assert result["content"] == "needle answer"
    assert emitted == ["needle answer"]
    assert result["metadata"]["backend"] == "cactus"
    assert result["metadata"]["mode"] == "complete"
    assert result["usage"]["tokens_out"] == 2

    assert len(FakeCactusAgent.instances) == 1
    agent = FakeCactusAgent.instances[0]
    assert agent.kwargs == {
        "tools": [RESPOND_TOOL],
        "stateless": True,
        "auto_date": False,
        "system": "Extract JSON.",
        "weights": "needle3.cact",
    }
    assert agent.complete_calls == [("Find the intent", 256)]

    adapter.generate(
        [{"role": "user", "content": "Another"}],
        {"system_prompt": "Extract JSON.", "max_tokens": 32},
        lambda _: None,
    )
    assert len(FakeCactusAgent.instances) == 1
    assert agent.complete_calls[-1] == ("Another", 32)

    adapter.generate(
        [{"role": "user", "content": "Changed"}],
        {"system_prompt": "Different system."},
        lambda _: None,
    )
    assert len(FakeCactusAgent.instances) == 2
    assert agent.closed is True


def test_cactus_run_mode_and_json_envelope(fake_cactus: Any) -> None:
    del fake_cactus
    tool_call = {"name": "lookup", "arguments": {"query": "rust"}}
    FakeCactusAgent.raw_result = {"function_calls": [tool_call]}
    adapter = CactusAdapter(
        {
            "cactus_mode": "run",
            "extra": {"cactus_tools": [{"name": "lookup"}]},
        }
    )
    emitted: list[str] = []
    result = adapter.generate(
        [{"role": "user", "content": "Call a tool"}],
        {},
        emitted.append,
    )
    assert json.loads(result["content"]) == {"function_calls": [tool_call]}
    assert emitted == [result["content"]]
    agent = FakeCactusAgent.instances[0]
    assert agent.kwargs["tools"] == [{"name": "lookup"}, RESPOND_TOOL]
    assert agent.run_calls == [("Call a tool", 512)]
    assert adapter.health() == ("healthy", "cactus-compute available")


def test_cactus_extracts_respond_tool_and_rejects_empty_result(
    fake_cactus: Any,
) -> None:
    del fake_cactus
    FakeCactusAgent.raw_result = {
        "type": "call",
        "function_calls": [
            {"name": "respond", "arguments": {"answer": "plain answer"}}
        ],
        "reasoning": "answered directly",
    }
    adapter = CactusAdapter({})
    emitted: list[str] = []
    result = adapter.generate(
        [{"role": "user", "content": "Answer briefly"}],
        {},
        emitted.append,
    )
    assert result["content"] == "plain answer"
    assert emitted == ["plain answer"]

    FakeCactusAgent.raw_result = {
        "type": "call",
        "function_calls": [],
        "reasoning": "no tools declared",
    }
    with pytest.raises(RuntimeError, match="no textual response: no tools declared"):
        adapter.generate(
            [{"role": "user", "content": "Answer briefly"}],
            {},
            lambda _: None,
        )


def test_cactus_reports_missing_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cactus", None)
    adapter = CactusAdapter({})
    status, detail = adapter.health()
    assert status == "unreachable"
    assert "cactus-compute is not installed" in detail


def test_paradee_synthesizes_audio_and_preserves_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import types

    calls: list[tuple[str, dict[str, Any]]] = []
    written: list[tuple[str, Any, int]] = []

    class FakeParadee:
        def __call__(self, text: str, voice: str = "af_heart", speed: float = 1.0) -> Any:
            calls.append((text, {"voice": voice, "speed": speed}))
            return [0.0, 0.1, -0.1]

    fake_paradee = types.SimpleNamespace(Paradee=FakeParadee, SAMPLE_RATE=24000)
    fake_soundfile = types.SimpleNamespace(
        write=lambda path, audio, sr: written.append((path, audio, sr))
    )
    monkeypatch.setitem(sys.modules, "paradee", fake_paradee)
    monkeypatch.setitem(sys.modules, "soundfile", fake_soundfile)

    adapter = ParadeeAdapter(
        {
            "paradee_voice": "bf_isabella",
            "paradee_speed": 1.1,
            "paradee_output_dir": str(tmp_path),
        }
    )
    assert adapter.health() == (
        "healthy",
        "paradee ready voice=bf_isabella speed=1.1",
    )

    deltas: list[str] = []
    result = adapter.generate(
        [{"role": "user", "content": "Hello from Paradee."}],
        {},
        deltas.append,
    )
    assert result["content"] == "Hello from Paradee."
    assert deltas == ["Hello from Paradee."]
    assert result["metadata"]["backend"] == "paradee"
    assert result["metadata"]["voice"] == "bf_isabella"
    assert result["metadata"]["speed"] == 1.1
    assert result["metadata"]["sample_rate"] == 24000
    assert calls == [("Hello from Paradee.", {"voice": "bf_isabella", "speed": 1.1})]
    assert len(written) == 1
    out_path, audio, sr = written[0]
    assert Path(out_path).parent == tmp_path
    assert Path(out_path).suffix == ".wav"
    assert audio == [0.0, 0.1, -0.1]
    assert sr == 24000
    assert result["metadata"]["audio_path"] == out_path


def test_paradee_reports_missing_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "paradee", None)
    adapter = ParadeeAdapter({})
    status, detail = adapter.health()
    assert status == "unreachable"
    assert "paradee is not installed" in detail
    assert "sahilmahendrakar/paradee" in detail
