"""Configuration schemas and YAML loader for LightAI."""

from __future__ import annotations

import os
import re
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from lightai.thread import Stage

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class AdapterType(str, Enum):
    """Supported backend adapter types."""

    OPENAI_COMPAT = "openai_compat"
    CACTUS = "cactus"
    STRIP_THINK = "strip_think"
    MOCK = "mock"


class ProcessMode(str, Enum):
    """How Processing (Center) modules execute."""

    SINGLE = "single"
    PARALLEL = "parallel"
    SEQUENTIAL = "sequential"


class ModuleConfig(BaseModel):
    """Declarative configuration for a single Sense, Process, or Move module."""

    id: str
    name: str
    stage: Stage
    adapter: AdapterType = AdapterType.OPENAI_COMPAT
    model: str = "mock-model"
    base_url: str | None = None
    api_key: str | None = None
    capabilities: list[str] = Field(default_factory=list)
    system_prompt: str | None = None
    temperature: float = 0.7
    max_tokens: int | None = None
    context_window: int | None = None
    timeout_seconds: float | None = 900.0
    priority: int = 0
    enabled: bool = True
    mock_response: str | None = None
    cactus_weights: str | None = None
    cactus_mode: str = "complete"  # complete | run


class LightAIConfig(BaseModel):
    """Top-level LightAI configuration."""

    name: str = "lightai"
    default_process_mode: ProcessMode = ProcessMode.SINGLE
    default_processor_id: str | None = None
    modules: list[ModuleConfig] = Field(default_factory=list)


def _expand_env(value: Any) -> Any:
    """Recursively expand ${ENV_VAR} placeholders in loaded YAML data."""
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value


def load_config(path: str | Path) -> LightAIConfig:
    """Load and validate a LightAI YAML configuration file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    expanded = _expand_env(raw)
    return LightAIConfig.model_validate(expanded)
