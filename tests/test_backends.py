"""Tests for model backends (OpenAICompatible, Callable, Mock)."""

import sys
from types import SimpleNamespace
from typing import Self

import httpx
import pytest

from lightai.ai import LightAI
from lightai.backends import (
    CactusBackend,
    CallableBackend,
    MockBackend,
    OpenAICompatibleBackend,
    StripThinkBackend,
)


async def test_mock_backend_keyword_routing() -> None:
    backend = MockBackend(
        response="default",
        keyword_responses={"python": "def solve(): pass"},
    )
    res1 = await backend.generate([{"role": "user", "content": "write python"}])
    res2 = await backend.generate([{"role": "user", "content": "hello"}])
    assert res1.content == "def solve(): pass"
    assert res2.content == "default"
    assert await backend.health_check() is True


async def test_callable_backend_sync_and_async() -> None:
    sync_backend = CallableBackend(lambda msgs: f"echo:{msgs[-1]['content']}")
    res_sync = await sync_backend.generate([{"role": "user", "content": "ping"}])
    assert res_sync.content == "echo:ping"

    async def async_fn(msgs: list[dict[str, str]]) -> str:
        return f"async:{msgs[-1]['content']}"

    async_backend = CallableBackend(async_fn)
    res_async = await async_backend.generate([{"role": "user", "content": "pong"}])
    assert res_async.content == "async:pong"
    assert await async_backend.health_check() is True


async def test_openai_compatible_backend_with_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "small-3b"}]})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "hello from small model"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        backend = OpenAICompatibleBackend(
            base_url="http://local-llm:8080",
            model="small-3b",
            api_key="test-key",
            client=client,
        )
        assert await backend.health_check() is True
        res = await backend.generate([{"role": "user", "content": "hi"}])
        assert res.content == "hello from small model"
        assert res.tokens_in == 10
        assert res.tokens_out == 5


async def test_cactus_backend_complete_and_run(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeCactusAgent:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def complete(self, query: str) -> dict[str, object]:
            return {"tool": "extract", "query": query}

        def run(self, query: str, max_new_tokens: int = 512) -> dict[str, object]:
            return {"results": [f"ran:{query}:{max_new_tokens}"]}

    fake_module = SimpleNamespace(Cactus=FakeCactusAgent)
    monkeypatch.setitem(sys.modules, "cactus", fake_module)

    complete_backend = CactusBackend(mode="complete")
    assert await complete_backend.health_check() is True
    res1 = await complete_backend.generate([{"role": "user", "content": "parse this"}])
    assert '"tool": "extract"' in res1.content

    run_backend = CactusBackend(mode="run", max_new_tokens=256)
    res2 = await run_backend.generate([{"role": "user", "content": "do it"}])
    assert "ran:do it:256" in res2.content


def test_rwkv7_needle3_config_loads() -> None:
    ai = LightAI.from_config("lightai.rwkv7-needle3.yaml")
    assert ai.modules.has("needle3")
    assert ai.modules.has("rwkv7_g1m")
    assert ai.modules.has("strip_think")


async def test_strip_think_backend() -> None:
    backend = StripThinkBackend()
    res1 = await backend.generate([{"role": "user", "content": "<think>internal</think>Final answer."}])
    assert res1.content == "Final answer."

    res2 = await backend.generate([{"role": "user", "content": "reasoning only</think>**Summary:** Done."}])
    assert res2.content == "**Summary:** Done."


