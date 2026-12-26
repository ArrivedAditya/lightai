"""Cactus/Needle 3 adapter for the LightAI Python sidecar."""

from __future__ import annotations

import importlib
import json
import time
from typing import Any, Callable

Emitter = Callable[[str], None]

# Cactus 4.x is a function-calling engine: an unconstrained prompt normally
# produces a call. A permissive responder tool gives plain completion plugins a
# concrete surface for their final answer while other declared tool calls are
# still returned as JSON.
RESPOND_TOOL = {
    "name": "respond",
    "description": "Return the final answer to the user in plain text.",
    "parameters": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "The complete final answer for the user.",
            }
        },
        "required": ["answer"],
    },
}


def _responder_tools(tools: Any) -> Any:
    if isinstance(tools, str) or not tools:
        return [RESPOND_TOOL] if not tools else tools
    if isinstance(tools, list):
        existing = {
            entry.get("name")
            for entry in tools
            if isinstance(entry, dict) and isinstance(entry.get("name"), str)
        }
        if "respond" in existing:
            return tools
        return [*tools, RESPOND_TOOL]
    return tools


class CactusAdapter:
    name = "cactus"

    def __init__(self, config: dict[str, Any]) -> None:
        self.weights = config.get("cactus_weights") or None
        self.mode = str(config.get("cactus_mode") or "complete")
        self.max_new_tokens = int(config.get("max_new_tokens") or 512)
        extra = config.get("extra") or {}
        tools = config.get("cactus_tools") or extra.get("cactus_tools") or []
        self.tools = tools if isinstance(tools, (list, str)) else []
        self._agent: Any = None
        self._agent_key: tuple[str, str | None] | None = None

    @staticmethod
    def _module():
        return importlib.import_module("cactus")

    def _agent_for(self, system: str | None) -> Any:
        key = (system or "", str(self.weights) if self.weights else None)
        if self._agent is not None and self._agent_key == key:
            return self._agent
        self._close_agent()
        kwargs: dict[str, Any] = {
            "tools": _responder_tools(self.tools),
            "stateless": True,
            "auto_date": False,
        }
        if system:
            kwargs["system"] = system
        if self.weights:
            kwargs["weights"] = self.weights
        module = self._module()
        agent_cls = getattr(module, "Cactus", None) or getattr(module, "Needle")
        self._agent = agent_cls(**kwargs)
        self._agent_key = key
        return self._agent

    def _close_agent(self) -> None:
        if self._agent is not None:
            try:
                self._agent.close()
            except Exception:  # noqa: BLE001 - best effort cleanup
                pass
        self._agent = None
        self._agent_key = None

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

    @staticmethod
    def _content_from_response(raw: Any) -> str:
        if isinstance(raw, str):
            return raw
        if not isinstance(raw, dict):
            return json.dumps(raw, ensure_ascii=False)
        for key in ("content", "response", "answer", "text"):
            value = raw.get(key)
            if isinstance(value, str):
                return value
        calls = raw.get("function_calls") or raw.get("suppressed_calls") or []
        if isinstance(calls, list) and calls:
            for call in calls:
                if not isinstance(call, dict):
                    continue
                arguments = call.get("arguments")
                if call.get("name") == "respond" and isinstance(arguments, dict):
                    for key in ("answer", "text", "content"):
                        answer = arguments.get(key)
                        if isinstance(answer, str):
                            return answer
                    if len(arguments) == 1:
                        only = next(iter(arguments.values()))
                        if isinstance(only, str):
                            return only
            return json.dumps({"function_calls": calls}, ensure_ascii=False)
        reasoning = raw.get("reasoning")
        detail = reasoning if isinstance(reasoning, str) and reasoning else "empty result"
        error = raw.get("error") or raw.get("error_code")
        if error:
            detail = f"{detail} ({error})"
        raise RuntimeError(f"cactus returned no textual response: {detail}")

    def generate(
        self,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        emit: Emitter,
    ) -> dict[str, Any]:
        query = str(messages[-1].get("content", "")) if messages else ""
        system = params.get("system_prompt") or None
        max_new_tokens = int(params.get("max_tokens") or self.max_new_tokens)
        agent = self._agent_for(system)

        started = time.perf_counter()
        if self.mode == "run":
            raw = agent.run(query, max_new_tokens=max_new_tokens)
        else:
            raw = agent.complete(query, max_new_tokens=max_new_tokens)
        latency_ms = (time.perf_counter() - started) * 1000

        content = self._content_from_response(raw)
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


if __name__ == "__main__":
    from ..protocol import main

    raise SystemExit(main())
