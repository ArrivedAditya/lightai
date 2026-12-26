"""JSON-Lines protocol loop for the LightAI Python sidecar."""

from __future__ import annotations

import importlib
import inspect
import json
import os
import platform
import sys
import traceback
from typing import Any, Callable

from . import PROTOCOL_VERSION

Emitter = Callable[[str], None]

# Reserve the real stdout for the JSON-Lines protocol. Third-party libraries
# (model installers, tokenizers, runtimes) sometimes print progress to stdout;
# main() redirects their output to stderr so it cannot corrupt protocol frames.
_PROTOCOL_OUT = sys.stdout


def _write(payload: dict[str, Any]) -> None:
    _PROTOCOL_OUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _PROTOCOL_OUT.flush()


def _tokens(messages: list[dict[str, Any]]) -> int:
    return sum(len(str(message.get("content", "")).split()) for message in messages)


class EchoAdapter:
    """Fallback adapter for protocol tests and simple local plugins."""

    name = "echo"

    def health(self) -> tuple[str, str]:
        return "healthy", "lightai sidecar ready"

    def generate(
        self,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        emit: Emitter,
    ) -> dict[str, Any]:
        content = str(messages[-1].get("content", "")) if messages else ""
        if content:
            emit(content)
        return {
            "content": content,
            "usage": {
                "tokens_in": _tokens(messages),
                "tokens_out": len(content.split()),
            },
            "metadata": {"backend": "python_sidecar", "adapter": self.name},
        }


class EntrypointAdapter:
    """Adapter that loads a user-provided Python object.

    ``entrypoint`` is either ``module`` or ``module:attribute``. The object may
    be a module/class/instance with ``generate(messages, params)`` and optional
    ``health()`` methods. ``generate`` may be sync or async.
    """

    def __init__(self, entrypoint: str) -> None:
        self.entrypoint = entrypoint
        self.name = entrypoint
        self.target = _load_entrypoint(entrypoint)

    def _health(self) -> tuple[str, str]:
        method = getattr(self.target, "health", None)
        if method is None:
            return "healthy", f"loaded {self.entrypoint}"
        result = method()
        if inspect.isawaitable(result):
            import asyncio

            result = asyncio.run(result)
        if isinstance(result, tuple):
            return str(result[0]), str(result[1])
        return ("healthy" if result else "unreachable"), self.entrypoint

    def health(self) -> tuple[str, str]:
        try:
            return self._health()
        except Exception as exc:  # noqa: BLE001 - report adapter failures
            return "unreachable", f"{type(exc).__name__}: {exc}"

    def generate(
        self,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        emit: Emitter,
    ) -> dict[str, Any]:
        method = getattr(self.target, "generate", None)
        if method is None:
            raise RuntimeError(f"{self.entrypoint} has no generate(messages, params) method")
        result = method(messages, params)
        if inspect.isawaitable(result):
            import asyncio

            result = asyncio.run(result)
        if isinstance(result, dict):
            content = str(result.get("content", ""))
            usage = result.get("usage") or {}
            metadata = result.get("metadata") or {}
        else:
            content = str(result)
            usage = {}
            metadata = {}
        if content:
            emit(content)
        return {
            "content": content,
            "usage": {
                "tokens_in": int(usage.get("tokens_in", _tokens(messages))),
                "tokens_out": int(usage.get("tokens_out", len(content.split()))),
            },
            "metadata": {"adapter": self.name, **metadata},
        }


def _load_entrypoint(entrypoint: str) -> Any:
    module_name, _, attribute = entrypoint.partition(":")
    if not module_name:
        raise ValueError("entrypoint must be 'module' or 'module:attribute'")
    module = importlib.import_module(module_name)
    target: Any = module
    if attribute:
        target = getattr(module, attribute)
    if inspect.isclass(target):
        target = target()
    return target


def build_adapter(config: dict[str, Any]) -> Any:
    kind = str(config.get("kind") or "")
    entrypoint = str(config.get("entrypoint") or "").strip()
    module = str(config.get("module") or "")

    if kind == "cactus_sidecar" or entrypoint == "cactus" or module.endswith(".cactus"):
        from .adapters.cactus import CactusAdapter

        return CactusAdapter(config)
    if kind == "rwkv_sidecar" or entrypoint == "rwkv" or module.endswith(".rwkv"):
        from .adapters.rwkv import RwkvAdapter

        return RwkvAdapter(config)
    if kind == "paradee_sidecar" or entrypoint == "paradee" or module.endswith(".paradee"):
        from .adapters.paradee import ParadeeAdapter

        return ParadeeAdapter(config)
    if entrypoint:
        return EntrypointAdapter(entrypoint)
    return EchoAdapter()


class Session:
    def __init__(self) -> None:
        self.adapter: Any = EchoAdapter()

    def initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        protocol = params.get("protocol", PROTOCOL_VERSION)
        if protocol != PROTOCOL_VERSION:
            raise RuntimeError(
                f"protocol mismatch: host speaks {PROTOCOL_VERSION}, client asked for {protocol}"
            )
        self.adapter = build_adapter(params.get("config") or {})
        return {
            "protocol": PROTOCOL_VERSION,
            "python": platform.python_version(),
            "env": sys.prefix,
            "adapter": getattr(self.adapter, "name", type(self.adapter).__name__),
        }

    def health(self) -> dict[str, Any]:
        status, detail = self.adapter.health()
        result = {"status": status, "detail": detail}
        model = getattr(self.adapter, "resolved_model", None)
        if model:
            result["model"] = str(model)
        return result

    def generate(self, request_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        messages = params.get("messages") or []
        generation = params.get("params") or {}
        emit = lambda delta: _write({"id": request_id, "event": "delta", "delta": delta})
        return self.adapter.generate(messages, generation, emit)


def _error(request_id: Any, message: str) -> None:
    _write({"id": request_id, "error": message})


def main() -> int:
    sys.stdout = sys.stderr
    session = Session()
    print(
        f"lightai-sidecar protocol={PROTOCOL_VERSION} python={platform.python_version()} "
        f"env={sys.prefix}",
        file=sys.stderr,
        flush=True,
    )
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            _error(None, f"invalid JSON: {exc}")
            continue

        request_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}

        try:
            if method == "initialize":
                result = session.initialize(params)
            elif method == "health":
                result = session.health()
            elif method == "generate":
                result = session.generate(request_id, params)
            elif method == "cancel":
                # One in-flight request per process. The Rust adapter terminates
                # the process after a cancellation grace period.
                result = {"cancelled": False, "detail": "one in-flight request per process"}
            elif method == "shutdown":
                _write({"id": request_id, "result": {"stopped": True}})
                return 0
            else:
                raise RuntimeError(f"unknown method: {method}")
        except Exception as exc:  # noqa: BLE001 - report failures over the protocol
            traceback.print_exc(file=sys.stderr)
            _error(request_id, f"{type(exc).__name__}: {exc}")
            continue

        _write({"id": request_id, "result": result})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
