"""ModelModule: a runtime-swappable organ (Sense, Processing, or Movement)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from lightai.backends import ModelBackend, build_backend_from_config
from lightai.config import ModuleConfig
from lightai.thread import Role, Stage, Thread


class ModuleResponse(BaseModel):
    """Structured response produced by a ModelModule."""

    content: str
    module_id: str
    stage: Stage
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelModule:
    """Wraps a small model backend as a hot-swappable body organ."""

    def __init__(
        self,
        id: str,
        name: str,
        stage: Stage,
        backend: ModelBackend,
        capabilities: list[str] | None = None,
        system_prompt: str | None = None,
        enabled: bool = True,
        priority: int = 0,
    ) -> None:
        self.id = id
        self.name = name
        self.stage = stage
        self.backend = backend
        self.capabilities = capabilities or []
        self.system_prompt = system_prompt
        self.enabled = enabled
        self.priority = priority

    @classmethod
    def from_config(cls, cfg: ModuleConfig) -> ModelModule:
        """Create a ModelModule from declarative ModuleConfig."""
        return cls(
            id=cfg.id,
            name=cfg.name,
            stage=cfg.stage,
            backend=build_backend_from_config(cfg),
            capabilities=list(cfg.capabilities),
            system_prompt=cfg.system_prompt,
            enabled=cfg.enabled,
            priority=cfg.priority,
        )

    async def execute(
        self,
        thread: Thread,
        prompt_override: str | None = None,
        **kwargs: Any,
    ) -> ModuleResponse:
        """Run this module against the Thread (or an explicit prompt_override)."""
        if prompt_override is not None:
            messages: list[dict[str, str]] = []
            if self.system_prompt:
                messages.append({"role": Role.SYSTEM.value, "content": self.system_prompt})
            messages.append({"role": Role.USER.value, "content": prompt_override})
        else:
            messages = thread.to_prompt_messages(system_prompt=self.system_prompt)

        result = await self.backend.generate(messages, **kwargs)
        return ModuleResponse(
            content=result.content,
            module_id=self.id,
            stage=self.stage,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            latency_ms=result.latency_ms,
            metadata=result.metadata,
        )

    async def health_check(self) -> bool:
        """Check whether the underlying backend is healthy."""
        return await self.backend.health_check()

    def to_summary(self) -> dict[str, Any]:
        """Return a serializable summary of this module."""
        return {
            "id": self.id,
            "name": self.name,
            "stage": self.stage.value,
            "capabilities": self.capabilities,
            "enabled": self.enabled,
            "priority": self.priority,
        }
