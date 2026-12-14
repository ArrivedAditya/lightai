"""Optional FastAPI HTTP server with OpenAI-compatible chat & runtime module swapping."""

from __future__ import annotations

import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from lightai.ai import LightAI
from lightai.backends import build_backend_from_config
from lightai.config import AdapterType, ModuleConfig
from lightai.module import ModelModule
from lightai.thread import Stage


class ChatMessageIn(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "lightai"
    messages: list[ChatMessageIn]
    stream: bool = False


class ToggleRequest(BaseModel):
    enabled: bool


class SwapModuleRequest(BaseModel):
    name: str | None = None
    stage: Stage | None = None
    adapter: AdapterType = AdapterType.OPENAI_COMPAT
    model: str = "mock-model"
    base_url: str | None = None
    api_key: str | None = None
    capabilities: list[str] = Field(default_factory=list)
    system_prompt: str | None = None
    temperature: float = 0.7
    priority: int | None = None
    mock_response: str | None = None


def create_app(ai: LightAI) -> FastAPI:
    """Create a FastAPI application wrapping a LightAI instance."""
    api = FastAPI(title=f"LightAI ({ai.name})", version="0.1.0")

    @api.get("/health")
    async def health() -> dict[str, Any]:
        checks = await ai.modules.health_check_all()
        return {"status": "ok", "modules": checks}

    @api.get("/v1/modules")
    async def list_modules() -> dict[str, list[dict[str, Any]]]:
        return {
            stage.value: [
                m.to_summary() for m in ai.modules.get_stage(stage, enabled_only=False)
            ]
            for stage in (Stage.SENSE, Stage.REFLEX, Stage.PROCESS, Stage.MOVE)
        }

    @api.post("/v1/modules/{module_id}/toggle")
    async def toggle_module(module_id: str, body: ToggleRequest) -> dict[str, Any]:
        if not ai.modules.has(module_id):
            raise HTTPException(status_code=404, detail=f"Module '{module_id}' not found")
        if body.enabled:
            await ai.modules.enable(module_id)
        else:
            await ai.modules.disable(module_id)
        return ai.modules.get(module_id).to_summary()

    @api.put("/v1/modules/{module_id}")
    async def swap_module(module_id: str, body: SwapModuleRequest) -> dict[str, Any]:
        if not ai.modules.has(module_id):
            raise HTTPException(status_code=404, detail=f"Module '{module_id}' not found")
        existing = ai.modules.get(module_id)
        cfg = ModuleConfig(
            id=module_id,
            name=body.name or existing.name,
            stage=body.stage or existing.stage,
            adapter=body.adapter,
            model=body.model,
            base_url=body.base_url,
            api_key=body.api_key,
            capabilities=body.capabilities or existing.capabilities,
            system_prompt=body.system_prompt if body.system_prompt is not None else existing.system_prompt,
            temperature=body.temperature,
            priority=body.priority if body.priority is not None else existing.priority,
            enabled=existing.enabled,
            mock_response=body.mock_response,
        )
        new_mod = ModelModule(
            id=cfg.id,
            name=cfg.name,
            stage=cfg.stage,
            backend=build_backend_from_config(cfg),
            capabilities=cfg.capabilities,
            system_prompt=cfg.system_prompt,
            enabled=cfg.enabled,
            priority=cfg.priority,
        )
        await ai.modules.swap(module_id, new_mod)
        return new_mod.to_summary()

    @api.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest) -> dict[str, Any]:
        user_messages = [m for m in body.messages if m.role == "user"]
        if not user_messages:
            raise HTTPException(status_code=400, detail="At least one user message is required.")
        prompt = user_messages[-1].content
        reply, thread = await ai.chat(prompt)
        tokens_in = sum(t.tokens_in for t in thread.traces)
        tokens_out = sum(t.tokens_out for t in thread.traces)
        return {
            "id": f"chatcmpl-{thread.id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": ai.name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": tokens_in,
                "completion_tokens": tokens_out,
                "total_tokens": tokens_in + tokens_out,
            },
        }

    return api
