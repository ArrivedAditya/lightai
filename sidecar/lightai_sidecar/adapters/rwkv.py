"""RWKV-7 G1m adapter backed by the official ``openai`` Python package.

The adapter talks to any OpenAI-compatible RWKV server (RWKV-Infer-Next,
llama.cpp, vLLM, ...) and passes reasoning controls such as
``reasoning_effort = "low"`` so G1m answers quickly with minimal thinking.
"""

from __future__ import annotations

import importlib
import os
import time
from typing import Any, Callable

Emitter = Callable[[str], None]


def _field(obj: Any, *names: str) -> Any:
    """Read an attribute that may live in an OpenAI SDK model's extras."""
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    extra = getattr(obj, "model_extra", None) or {}
    for name in names:
        value = extra.get(name)
        if value is not None:
            return value
    return None


def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(len(str(message.get("content", "")).split()) for message in messages)


class RwkvAdapter:
    name = "rwkv"

    def __init__(self, config: dict[str, Any]) -> None:
        base_url = str(
            config.get("base_url")
            or os.environ.get("OPENAI_BASE_URL")
            or "http://localhost:8081"
        ).rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"
        self.base_url = base_url
        self.model = str(config.get("model") or "rwkv7-g1m")
        self.api_key = str(
            config.get("api_key")
            or os.environ.get("OPENAI_API_KEY")
            or "lightai-local"
        )
        self.timeout = float(config.get("timeout_seconds") or 900)
        self.max_new_tokens = int(config.get("max_new_tokens") or 2048)
        effort = config.get("reasoning_effort")
        self.reasoning_effort = (
            str(effort).strip().lower() if effort not in (None, "") else None
        )
        self.reasoning_effort = self.reasoning_effort or None
        thinking = config.get("thinking")
        self.thinking = None if thinking is None else bool(thinking)
        budget = config.get("reasoning_budget")
        self.reasoning_budget = None if budget is None else int(budget)
        self._client_obj: Any = None
        self.resolved_model: str | None = None

    @staticmethod
    def _openai() -> Any:
        try:
            return importlib.import_module("openai")
        except ImportError as exc:
            raise RuntimeError(
                "openai is not installed in this Python environment "
                "(run `uv add openai` in your project)"
            ) from exc

    def _client(self) -> Any:
        if self._client_obj is None:
            openai = self._openai()
            self._client_obj = openai.OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout,
                max_retries=0,
            )
        return self._client_obj

    def health(self) -> tuple[str, str]:
        try:
            client = self._client()
        except Exception as exc:  # noqa: BLE001 - report environment failures
            return "unreachable", str(exc)
        try:
            models = client.models.list()
        except Exception as exc:  # noqa: BLE001 - report server failures
            return "unreachable", f"{type(exc).__name__}: {exc}"
        data = getattr(models, "data", None) or []
        ids = [str(item.id) for item in data if getattr(item, "id", None)]
        if ids:
            self.resolved_model = (
                self.model if self.model in ids else ids[0]
            )
        return "healthy", f"{self.base_url} model={self.resolved_model or self.model}"

    def _extra_body(self) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if self.reasoning_effort is not None:
            extra["reasoning_effort"] = self.reasoning_effort
        if self.thinking is not None:
            extra["thinking"] = self.thinking
            extra["chat_template_kwargs"] = {
                "thinking": self.thinking,
                "enable_thinking": self.thinking,
            }
        if self.reasoning_budget is not None:
            extra["reasoning_budget"] = self.reasoning_budget
        return extra

    def _chat_messages(
        self, messages: list[dict[str, Any]], params: dict[str, Any]
    ) -> list[dict[str, str]]:
        chat: list[dict[str, str]] = []
        system = params.get("system_prompt")
        has_system = any(message.get("role") == "system" for message in messages)
        if system and not has_system:
            chat.append({"role": "system", "content": str(system)})
        for message in messages:
            chat.append(
                {
                    "role": str(message.get("role") or "user"),
                    "content": str(message.get("content") or ""),
                }
            )
        return chat

    def generate(
        self,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        emit: Emitter,
    ) -> dict[str, Any]:
        client = self._client()
        chat_messages = self._chat_messages(messages, params)

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": chat_messages,
            "stream": True,
        }
        temperature = params.get("temperature")
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        max_tokens = params.get("max_tokens") or self.max_new_tokens
        if max_tokens:
            kwargs["max_tokens"] = int(max_tokens)
        top_p = params.get("top_p")
        if top_p is not None:
            kwargs["top_p"] = float(top_p)
        stop = params.get("stop") or []
        if stop:
            kwargs["stop"] = stop
        extra_body = self._extra_body()
        if extra_body:
            kwargs["extra_body"] = extra_body

        started = time.perf_counter()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tokens_in = 0
        tokens_out = 0
        response_model: str | None = None

        stream = client.chat.completions.create(**kwargs)
        for chunk in stream:
            chunk_model = getattr(chunk, "model", None)
            if chunk_model:
                response_model = str(chunk_model)
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                prompt_tokens = _field(usage, "prompt_tokens")
                completion_tokens = _field(usage, "completion_tokens")
                if prompt_tokens:
                    tokens_in = int(prompt_tokens)
                if completion_tokens:
                    tokens_out = int(completion_tokens)
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue
            text = _field(delta, "content")
            if isinstance(text, str) and text:
                content_parts.append(text)
                emit(text)
            reasoning = _field(delta, "reasoning_content", "reasoning")
            if isinstance(reasoning, str) and reasoning:
                reasoning_parts.append(reasoning)

        latency_ms = (time.perf_counter() - started) * 1000
        content = "".join(content_parts)
        reasoning_content = "".join(reasoning_parts)
        if not tokens_in:
            tokens_in = _estimate_tokens(messages)
        if not tokens_out:
            tokens_out = len(content.split())
        model_name = response_model or self.resolved_model or self.model
        self.resolved_model = model_name
        metadata: dict[str, Any] = {
            "backend": "rwkv",
            "adapter": self.name,
            "model": model_name,
            "base_url": self.base_url,
            "reasoning_effort": self.reasoning_effort,
            "thinking": self.thinking,
            "latency_ms": round(latency_ms, 2),
        }
        if reasoning_content:
            metadata["reasoning_content"] = reasoning_content
        return {
            "content": content,
            "usage": {"tokens_in": tokens_in, "tokens_out": tokens_out},
            "metadata": metadata,
        }


if __name__ == "__main__":
    from ..protocol import main

    raise SystemExit(main())
