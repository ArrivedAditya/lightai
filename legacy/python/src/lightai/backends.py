"""Model backends for LightAI: OpenAI-compatible HTTP, Python callables, and mocks."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import re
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
        timeout_seconds: float | None = 900.0,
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
        timeout = httpx.Timeout(connect=10.0, read=self.timeout_seconds, write=30.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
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


class CactusBackend(ModelBackend):
    """Official Cactus Compute SDK backend for Needle 3 tool-calling & extraction."""

    def __init__(
        self,
        tools: list[Any] | None = None,
        system_prompt: str | None = None,
        weights: str | None = None,
        mode: str = "complete",
        max_new_tokens: int = 512,
    ) -> None:
        self.tools = tools or []
        self.system_prompt = system_prompt
        self.weights = weights
        self.mode = mode
        self.max_new_tokens = max_new_tokens

    def _run_sync(self, query: str) -> Any:
        try:
            cactus = importlib.import_module("cactus")
        except ImportError as exc:
            raise ImportError(
                "cactus-compute is required for CactusBackend. "
                "Install with: uv sync --extra cactus"
            ) from exc

        kwargs: dict[str, Any] = {"tools": self.tools}
        if self.system_prompt is not None:
            kwargs["system"] = self.system_prompt
        if self.weights is not None:
            kwargs["weights"] = self.weights

        with cactus.Cactus(**kwargs) as agent:
            if self.mode == "run":
                return agent.run(query, max_new_tokens=self.max_new_tokens)
            return agent.complete(query)

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> BackendResult:
        query = messages[-1]["content"] if messages else ""
        start = time.perf_counter()
        raw = await asyncio.to_thread(self._run_sync, query)
        latency_ms = (time.perf_counter() - start) * 1000
        content = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        return BackendResult(
            content=content,
            latency_ms=round(latency_ms, 2),
            metadata={"backend": "cactus", "mode": self.mode},
        )

    async def health_check(self) -> bool:
        try:
            importlib.import_module("cactus")
            return True
        except ImportError:
            return False


_THINK_PAIRED_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


def strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> or dangling ...</think> reasoning blocks."""
    cleaned = _THINK_PAIRED_RE.sub("", text)
    if _THINK_CLOSE_RE.search(cleaned):
        cleaned = _THINK_CLOSE_RE.split(cleaned)[-1]
    return cleaned.strip()


class StripThinkBackend(ModelBackend):
    """Deterministic Stage.MOVE backend that strips <think> reasoning blocks."""

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> BackendResult:
        raw = messages[-1]["content"] if messages else ""
        # Extract the "Current draft: ..." section if invoked by ThreadEngine._run_move
        marker = "Current draft: "
        if marker in raw:
            draft = raw.split(marker, 1)[1].rsplit("\n\nProduce the final unified response.", 1)[0]
        else:
            draft = raw
        return BackendResult(
            content=strip_think_blocks(draft),
            latency_ms=0.1,
            metadata={"backend": "strip_think"},
        )

    async def health_check(self) -> bool:
        return True


def build_backend_from_config(cfg: ModuleConfig) -> ModelBackend:
    """Instantiate a ModelBackend from a ModuleConfig."""
    if cfg.adapter == AdapterType.MOCK:
        return MockBackend(response=cfg.mock_response or f"[{cfg.id}] mock response")
    if cfg.adapter == AdapterType.STRIP_THINK:
        return StripThinkBackend()
    if cfg.adapter == AdapterType.CACTUS:
        return CactusBackend(
            system_prompt=cfg.system_prompt,
            weights=cfg.cactus_weights,
            mode=cfg.cactus_mode,
            max_new_tokens=cfg.max_tokens or 512,
        )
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
