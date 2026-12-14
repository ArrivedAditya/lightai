"""Cactus/Needle 3 adapter for the LightAI Python sidecar."""

from __future__ import annotations

import importlib
import json
import time
from typing import Any, Callable

Emitter = Callable[[str], None]


class CactusAdapter:
    name = "cactus"

    def __init__(self, config: dict[str, Any]) -> None:
        self.weights = config.get("cactus_weights") or None
        self.mode = str(config.get("cactus_mode") or "complete")
        self.max_new_tokens = int(config.get("max_new_tokens") or 512)

    @staticmethod
    def _module():
        return importlib.import_module("cactus")

    def health(self) -> tuple[str, str]:
        try:
            self._module()
            return "healthy", "cactus-compute available"
        except ImportError:
            return (
                "unreachable",
                "cactus-compute is not installed in this Python environment "
                "(run `uv add cactus-compute` in your project)",
            )

    def generate(
        self,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        emit: Emitter,
    ) -> dict[str, Any]:
        cactus = self._module()
        query = str(messages[-1].get("content", "")) if messages else ""
        system = params.get("system_prompt") or None
        max_new_tokens = int(params.get("max_tokens") or self.max_new_tokens)

        kwargs: dict[str, Any] = {"tools": []}
        if system:
            kwargs["system"] = system
        if self.weights:
            kwargs["weights"] = self.weights

        started = time.perf_counter()
        with cactus.Cactus(**kwargs) as agent:
            if self.mode == "run":
                raw = agent.run(query, max_new_tokens=max_new_tokens)
            else:
                raw = agent.complete(query)
        latency_ms = (time.perf_counter() - started) * 1000

        content = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        if content:
            emit(content)
        return {
            "content": content,
            "usage": {
                "tokens_in": sum(
                    len(str(message.get("content", "")).split()) for message in messages
                ),
                "tokens_out": len(content.split()),
            },
            "metadata": {
                "backend": "cactus",
                "adapter": self.name,
                "mode": self.mode,
                "latency_ms": round(latency_ms, 2),
            },
        }
