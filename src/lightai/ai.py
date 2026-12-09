"""LightAI: unified single-AI facade over Sense, Processing, and Movement modules."""

from __future__ import annotations

from pathlib import Path

from lightai.config import LightAIConfig, ProcessMode, load_config
from lightai.engine import ThreadEngine
from lightai.manager import ModuleManager
from lightai.thread import Role, Thread


class LightAI:
    """Unified AI combining smaller runtime-swappable modules over a shared Thread."""

    def __init__(
        self,
        manager: ModuleManager,
        default_process_mode: ProcessMode = ProcessMode.SINGLE,
        default_processor_id: str | None = None,
        name: str = "lightai",
    ) -> None:
        self.name = name
        self.modules = manager
        self.engine = ThreadEngine(
            manager=manager,
            default_process_mode=default_process_mode,
            default_processor_id=default_processor_id,
        )

    @classmethod
    def from_config(cls, path: str | Path) -> LightAI:
        """Load a LightAI instance from a YAML configuration file."""
        cfg: LightAIConfig = load_config(path)
        manager = ModuleManager.from_configs(cfg.modules)
        return cls(
            manager=manager,
            default_process_mode=cfg.default_process_mode,
            default_processor_id=cfg.default_processor_id,
            name=cfg.name,
        )

    def create_thread(self) -> Thread:
        """Create a new shared Thread (nervous system) for a conversation."""
        return Thread()

    async def chat(
        self,
        prompt: str,
        thread: Thread | None = None,
        process_mode: ProcessMode | None = None,
        processor_ids: list[str] | None = None,
    ) -> tuple[str, Thread]:
        """Send a stimulus through Sense -> Process -> Move and return (reply, thread)."""
        active_thread = thread or self.create_thread()
        active_thread.add_message(role=Role.USER, content=prompt)
        resp = await self.engine.run(
            active_thread,
            process_mode=process_mode,
            processor_ids=processor_ids,
        )
        return resp.content, active_thread

    async def ask(
        self,
        prompt: str,
        process_mode: ProcessMode | None = None,
        processor_ids: list[str] | None = None,
    ) -> str:
        """One-shot convenience helper that returns only the final response text."""
        reply, _ = await self.chat(
            prompt,
            process_mode=process_mode,
            processor_ids=processor_ids,
        )
        return reply
