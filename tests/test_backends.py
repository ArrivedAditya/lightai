"""Tests for model backends (OpenAICompatible, Callable, Mock)."""

import httpx

from lightai.backends import CallableBackend, MockBackend, OpenAICompatibleBackend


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
