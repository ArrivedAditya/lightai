"""The Thread: shared nervous system connecting Sense, Processing, and Movement modules."""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class Stage(str, Enum):
    """Body stages for LightAI modules."""

    SENSE = "sense"       # Input: perception & signal encoding
    REFLEX = "reflex"     # Fast-path: immediate tool/action bypasses slow processing
    PROCESS = "process"   # Center: reasoning & specialist processing
    MOVE = "move"         # Output: synthesis, speech & action


class Role(str, Enum):
    """Message roles on a Thread."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class Message(BaseModel):
    """A single message/impulse carried on a Thread."""

    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    role: Role
    content: str
    module_id: str | None = None
    stage: Stage | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class TraceEvent(BaseModel):
    """Observability event recorded as impulses flow through the body."""

    step: int
    stage: Stage
    module_id: str
    action: Literal["run", "swap", "error"]
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    details: dict[str, Any] = Field(default_factory=dict)


class Thread(BaseModel):
    """Shared context, memory, and trace bus connecting all modules."""

    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    parent_id: str | None = None
    messages: list[Message] = Field(default_factory=list)
    state: dict[str, Any] = Field(default_factory=dict)
    traces: list[TraceEvent] = Field(default_factory=list)

    def add_message(
        self,
        role: Role,
        content: str,
        module_id: str | None = None,
        stage: Stage | None = None,
    ) -> Message:
        """Append a message to the thread and return it."""
        msg = Message(role=role, content=content, module_id=module_id, stage=stage)
        self.messages.append(msg)
        return msg

    def add_trace(
        self,
        stage: Stage,
        module_id: str,
        action: Literal["run", "swap", "error"],
        latency_ms: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
        details: dict[str, Any] | None = None,
    ) -> TraceEvent:
        """Record an execution trace event with an auto-incremented step number."""
        event = TraceEvent(
            step=len(self.traces) + 1,
            stage=stage,
            module_id=module_id,
            action=action,
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            details=details or {},
        )
        self.traces.append(event)
        return event

    def latest_user_message(self) -> str:
        """Return the content of the most recent user message, or empty string."""
        for msg in reversed(self.messages):
            if msg.role == Role.USER:
                return msg.content
        return ""

    def to_prompt_messages(self, system_prompt: str | None = None) -> list[dict[str, str]]:
        """Convert thread messages into chat-completion format."""
        prompt: list[dict[str, str]] = []
        if system_prompt:
            prompt.append({"role": Role.SYSTEM.value, "content": system_prompt})
        for msg in self.messages:
            prompt.append({"role": msg.role.value, "content": msg.content})
        return prompt

    def fork(self) -> Thread:
        """Create an isolated child thread for parallel Processing execution."""
        return Thread(
            parent_id=self.id,
            messages=deepcopy(self.messages),
            state=deepcopy(self.state),
            traces=[],
        )

    def merge(self, branches: list[Thread]) -> None:
        """Merge trace events from child branches back into this thread."""
        for branch in branches:
            for trace in branch.traces:
                self.add_trace(
                    stage=trace.stage,
                    module_id=trace.module_id,
                    action=trace.action,
                    latency_ms=trace.latency_ms,
                    tokens_in=trace.tokens_in,
                    tokens_out=trace.tokens_out,
                    details={**trace.details, "branch_id": branch.id},
                )
