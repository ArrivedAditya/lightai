"""ModuleManager: concurrency-safe runtime registry for hot-swapping modules."""

from __future__ import annotations

import asyncio

from lightai.config import ModuleConfig
from lightai.module import ModelModule
from lightai.thread import Stage


class ModuleManager:
    """Manages Sense, Processing, and Movement modules with runtime hot-swapping."""

    def __init__(self) -> None:
        self._modules: dict[str, ModelModule] = {}
        self._lock = asyncio.Lock()

    @classmethod
    def from_configs(cls, configs: list[ModuleConfig]) -> ModuleManager:
        """Build a ModuleManager from a list of ModuleConfig entries."""
        manager = cls()
        for cfg in configs:
            manager._modules[cfg.id] = ModelModule.from_config(cfg)
        return manager

    async def register(self, module: ModelModule) -> None:
        """Register a new module (or overwrite if the same ID is registered)."""
        async with self._lock:
            self._modules[module.id] = module

    async def swap(self, module_id: str, new_module: ModelModule) -> ModelModule:
        """Atomically replace an existing module at runtime and return the old one."""
        async with self._lock:
            if module_id not in self._modules:
                raise KeyError(f"Module '{module_id}' is not registered.")
            old_module = self._modules[module_id]
            if new_module.id != module_id:
                del self._modules[module_id]
            self._modules[new_module.id] = new_module
            return old_module

    async def unregister(self, module_id: str) -> ModelModule:
        """Remove a module by ID and return it."""
        async with self._lock:
            if module_id not in self._modules:
                raise KeyError(f"Module '{module_id}' is not registered.")
            return self._modules.pop(module_id)

    async def enable(self, module_id: str) -> None:
        """Enable a registered module at runtime."""
        async with self._lock:
            self._get_unlocked(module_id).enabled = True

    async def disable(self, module_id: str) -> None:
        """Disable a registered module at runtime without removing it."""
        async with self._lock:
            self._get_unlocked(module_id).enabled = False

    def _get_unlocked(self, module_id: str) -> ModelModule:
        if module_id not in self._modules:
            raise KeyError(f"Module '{module_id}' is not registered.")
        return self._modules[module_id]

    def get(self, module_id: str) -> ModelModule:
        """Get a registered module by ID."""
        return self._get_unlocked(module_id)

    def has(self, module_id: str) -> bool:
        """Return True if a module ID is registered."""
        return module_id in self._modules

    def get_stage(self, stage: Stage, enabled_only: bool = True) -> list[ModelModule]:
        """Return modules for a given body stage, sorted by descending priority."""
        mods = [
            m
            for m in self._modules.values()
            if m.stage == stage and (not enabled_only or m.enabled)
        ]
        return sorted(mods, key=lambda m: m.priority, reverse=True)

    def list_modules(self) -> list[ModelModule]:
        """Return all registered modules."""
        return list(self._modules.values())

    async def health_check_all(self) -> dict[str, bool]:
        """Run health_check() concurrently on all registered modules."""
        mods = self.list_modules()
        results = await asyncio.gather(*(m.health_check() for m in mods), return_exceptions=True)
        return {
            mod.id: (res is True)
            for mod, res in zip(mods, results, strict=True)
        }
