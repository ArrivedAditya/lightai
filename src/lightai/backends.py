"""Model backends for LightAI: OpenAI-compatible HTTP, Python callables, and mocks."""

from __future__ import annotations

import inspect
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from pydantic import BaseModel, Field

from lightai.config import AdapterType, ModuleConfig


class BackendResult(BaseModel):
    """Raw output from a ModelBackend before module metadata is attached."""

    content: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelBackend(ABC):
    """Uniform async interface for any small model backend."""

    @abstractmethod
    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> BackendResult:
        """Generate a completion from chat-formatted messages."""

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if the backend is reachable and ready."""


class OpenAICompatibleBackend(ModelBackend):
    """Backend for any /v1/chat/completions HTTP server (llama.cpp, vLLM, LM Studio, APIs)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        timeout_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._external_client = client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/v1/chat/completions"
        if self._external_client is not None:
            resp = await self._external_client.post(url, json=payload, headers=self._headers())
            resp.raise_for_status()
            return resp.json()
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(url, json=payload, headers=self._headers())
            resp.raise_for_status()
            return resp.json()

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> BackendResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", self.temperature),
        }
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        start = time.perf_counter()
        data = await self._post_chat(payload)
        latency_ms = (time.perf_counter() - start) * 1000

        choices = data.get("choices") or []
        content = ""
        if choices:
            content = (choices[0].get("message") or {}).get("content", "")
        usage = data.get("usage") or {}
        return BackendResult(
            content=content,
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=int(usage.get("completion_tokens", 0)),
            latency_ms=round(latency_ms, 2),
            metadata={"model": self.model},
        )

    async def health_check(self) -> bool:
        url = f"{self.base_url}/v1/models"
        try:
            if self._external_client is not None:
                resp = await self._external_client.get(url, headers=self._headers())
            else:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(url, headers=self._headers())
            return resp.status_code < 400
        except httpx.HTTPError:
            return False


SyncOrAsyncFn = Callable[[list[dict[str, str]]], str | Awaitable[str]]


class CallableBackend(ModelBackend):
    """In-process Python callable backend for lightweight rules, formatters, or custom logic."""

    def __init__(self, fn: SyncOrAsyncFn) -> None:
        self.fn = fn

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> BackendResult:
        start = time.perf_counter()
        result = self.fn(messages)
        if inspect.isawaitable(result):
            result = await result
        latency_ms = (time.perf_counter() - start) * 1000
        return BackendResult(content=str(result), latency_ms=round(latency_ms, 2))

    async def health_check(self) -> bool:
        return True


class MockBackend(ModelBackend):
    """Deterministic mock backend for offline testing and dry-runs."""

    def __init__(
        self,
        response: str = "mock response",
        keyword_responses: dict[str, str] | None = None,
        healthy: bool = True,
    ) -> None:
        self.response = response
        self.keyword_responses = keyword_responses or {}
        self.healthy = healthy
        self.calls: list[list[dict[str, str]]] = []

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> BackendResult:
        self.calls.append(messages)
        last_content = messages[-1]["content"].lower() if messages else ""
        chosen = self.response
        for kw, reply in self.keyword_responses.items():
            if kw.lower() in last_content:
                chosen = reply
                break
        return BackendResult(
            content=chosen,
            tokens_in=sum(len(m["content"].split()) for m in messages),
            tokens_out=len(chosen.split()),
            latency_ms=1.0,
        )

    async def health_check(self) -> bool:
        return self.healthy


def build_backend_from_config(cfg: ModuleConfig) -> ModelBackend:
    """Instantiate a ModelBackend from a ModuleConfig."""
    if cfg.adapter == AdapterType.MOCK:
        return MockBackend(response=cfg.mock_response or f"[{cfg.id}] mock response")
    if cfg.adapter == AdapterType.OPENAI_COMPAT:
        if not cfg.base_url:
            raise ValueError(f"Module '{cfg.id}' uses openai_compat adapter but has no base_url.")
        return OpenAICompatibleBackend(
            base_url=cfg.base_url,
            model=cfg.model,
            api_key=cfg.api_key,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout_seconds=cfg.timeout_seconds,
        )
    raise ValueError(f"Unsupported adapter type: {cfg.adapter}")
