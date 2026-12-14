"""ThreadEngine: orchestrates Sense -> Processing -> Movement over a Thread."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from lightai.config import ProcessMode
from lightai.manager import ModuleManager
from lightai.module import ModelModule, ModuleResponse
from lightai.thread import Role, Stage, Thread

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _parse_json_dict(text: str) -> dict[str, Any] | None:
    """Attempt to parse a JSON object from model output, stripping code fences."""
    cleaned = _FENCE_RE.sub("", text.strip()).strip()
    if not cleaned.startswith("{"):
        return None
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class ThreadEngine:
    """Executes the Sense -> Processing -> Movement pipeline over a shared Thread."""

    def __init__(
        self,
        manager: ModuleManager,
        default_process_mode: ProcessMode = ProcessMode.SINGLE,
        default_processor_id: str | None = None,
    ) -> None:
        self.manager = manager
        self.default_process_mode = default_process_mode
        self.default_processor_id = default_processor_id

    async def run(
        self,
        thread: Thread,
        process_mode: ProcessMode | None = None,
        processor_ids: list[str] | None = None,
    ) -> ModuleResponse:
        """Run one full Sense -> Reflex -> Process -> Move cycle on the given Thread."""
        # Reset per-turn transient state while preserving conversation messages
        thread.state.pop("selected_processors", None)
        thread.state.pop("process_mode", None)
        thread.state.pop("reflex_triggered", None)
        thread.state["perceptions"] = {}
        thread.state["thoughts"] = {}

        await self._run_sense(thread)
        reflex_resp = await self._run_reflex(thread)
        if reflex_resp is not None:
            final_resp = await self._run_move(thread, fallback=reflex_resp)
        else:
            last_process_resp = await self._run_process(
                thread,
                mode_override=process_mode,
                processor_ids_override=processor_ids,
            )
            final_resp = await self._run_move(thread, fallback=last_process_resp)

        thread.add_message(
            role=Role.ASSISTANT,
            content=final_resp.content,
            module_id=final_resp.module_id,
            stage=final_resp.stage,
        )
        return final_resp

    @staticmethod
    def _is_reflex_pass(content: str) -> bool:
        """Return True when a reflex module declines to handle the stimulus."""
        stripped = content.strip()
        if not stripped or stripped.lower() in {"null", "none", "pass", "escalate"}:
            return True
        parsed = _parse_json_dict(stripped)
        if parsed is not None:
            if parsed.get("escalate") is True:
                return True
            if "results" in parsed and not parsed["results"]:
                return True
            if "tool_calls" in parsed and not parsed["tool_calls"]:
                return True
            if "function_calls" in parsed and not parsed["function_calls"]:
                return True
        return False

    async def _run_reflex(self, thread: Thread) -> ModuleResponse | None:
        reflex_modules = self.manager.get_stage(Stage.REFLEX, enabled_only=True)
        for mod in reflex_modules:
            try:
                resp = await mod.execute(thread)
            except Exception as exc:  # noqa: BLE001 - isolate failing reflex organs
                thread.add_trace(
                    stage=Stage.REFLEX,
                    module_id=mod.id,
                    action="error",
                    details={"error": str(exc)},
                )
                continue

            if self._is_reflex_pass(resp.content):
                continue

            thread.state["reflex_triggered"] = mod.id
            thread.state["thoughts"][mod.id] = resp.content
            thread.add_trace(
                stage=Stage.REFLEX,
                module_id=mod.id,
                action="run",
                latency_ms=resp.latency_ms,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
            )
            return resp
        return None

    async def _run_sense(self, thread: Thread) -> None:
        sense_modules = self.manager.get_stage(Stage.SENSE, enabled_only=True)
        if not sense_modules:
            return

        processors = self.manager.get_stage(Stage.PROCESS, enabled_only=True)
        catalog = [
            {"id": p.id, "capabilities": p.capabilities, "priority": p.priority}
            for p in processors
        ]
        stimulus = thread.latest_user_message()
        sense_prompt = (
            f"Stimulus: {stimulus}\n"
            f"Available processing modules: {json.dumps(catalog)}"
        )

        for mod in sense_modules:
            try:
                resp = await mod.execute(thread, prompt_override=sense_prompt)
            except Exception as exc:  # noqa: BLE001 - isolate failing sense organs
                thread.add_trace(
                    stage=Stage.SENSE,
                    module_id=mod.id,
                    action="error",
                    details={"error": str(exc)},
                )
                continue

            thread.add_trace(
                stage=Stage.SENSE,
                module_id=mod.id,
                action="run",
                latency_ms=resp.latency_ms,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
            )

            parsed = _parse_json_dict(resp.content)
            if parsed is None:
                thread.state["perceptions"][mod.id] = resp.content
                continue

            if "perceptions" in parsed and isinstance(parsed["perceptions"], dict):
                thread.state["perceptions"].update(parsed["perceptions"])
            if "selected_processors" in parsed and isinstance(parsed["selected_processors"], list):
                thread.state["selected_processors"] = [
                    str(pid) for pid in parsed["selected_processors"]
                ]
            if "process_mode" in parsed:
                try:
                    thread.state["process_mode"] = ProcessMode(str(parsed["process_mode"]).lower())
                except ValueError:
                    pass

    def _resolve_processors(self, thread: Thread, override: list[str] | None) -> list[ModelModule]:
        available = {m.id: m for m in self.manager.get_stage(Stage.PROCESS, enabled_only=True)}
        if not available:
            raise RuntimeError("No enabled Processing (Stage.PROCESS) modules available.")

        requested = override or thread.state.get("selected_processors") or []
        selected = [available[pid] for pid in requested if pid in available]
        if selected:
            return selected

        if self.default_processor_id and self.default_processor_id in available:
            return [available[self.default_processor_id]]

        # Fall back to highest-priority enabled Processing module
        return [self.manager.get_stage(Stage.PROCESS, enabled_only=True)[0]]

    async def _run_process(
        self,
        thread: Thread,
        mode_override: ProcessMode | None,
        processor_ids_override: list[str] | None,
    ) -> ModuleResponse:
        processors = self._resolve_processors(thread, processor_ids_override)
        mode = mode_override or thread.state.get("process_mode") or self.default_process_mode

        if mode == ProcessMode.SINGLE or len(processors) == 1:
            return await self._exec_single_processor(thread, processors[0])

        if mode == ProcessMode.PARALLEL:
            return await self._exec_parallel_processors(thread, processors)

        return await self._exec_sequential_processors(thread, processors)

    async def _exec_single_processor(self, thread: Thread, mod: ModelModule) -> ModuleResponse:
        resp = await mod.execute(thread)
        thread.state["thoughts"][mod.id] = resp.content
        thread.add_trace(
            stage=Stage.PROCESS,
            module_id=mod.id,
            action="run",
            latency_ms=resp.latency_ms,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
        )
        return resp

    async def _exec_parallel_processors(
        self,
        thread: Thread,
        processors: list[ModelModule],
    ) -> ModuleResponse:
        branches = [thread.fork() for _ in processors]

        async def _run_branch(branch: Thread, mod: ModelModule) -> ModuleResponse:
            resp = await mod.execute(branch)
            branch.add_trace(
                stage=Stage.PROCESS,
                module_id=mod.id,
                action="run",
                latency_ms=resp.latency_ms,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
            )
            return resp

        results = await asyncio.gather(
            *(_run_branch(b, m) for b, m in zip(branches, processors, strict=True)),
            return_exceptions=True,
        )

        succeeded: list[ModuleResponse] = []
        good_branches: list[Thread] = []
        for branch, mod, res in zip(branches, processors, results, strict=True):
            if isinstance(res, BaseException):
                thread.add_trace(
                    stage=Stage.PROCESS,
                    module_id=mod.id,
                    action="error",
                    details={"error": str(res)},
                )
            else:
                succeeded.append(res)
                good_branches.append(branch)
                thread.state["thoughts"][mod.id] = res.content

        thread.merge(good_branches)
        if not succeeded:
            raise RuntimeError("All parallel Processing modules failed.")

        if len(succeeded) == 1:
            return succeeded[0]

        combined = "\n\n".join(f"[{r.module_id}]: {r.content}" for r in succeeded)
        return ModuleResponse(
            content=combined,
            module_id="+".join(r.module_id for r in succeeded),
            stage=Stage.PROCESS,
            tokens_in=sum(r.tokens_in for r in succeeded),
            tokens_out=sum(r.tokens_out for r in succeeded),
            latency_ms=max(r.latency_ms for r in succeeded),
        )

    async def _exec_sequential_processors(
        self,
        thread: Thread,
        processors: list[ModelModule],
    ) -> ModuleResponse:
        stimulus = thread.latest_user_message()
        last_resp: ModuleResponse | None = None

        for idx, mod in enumerate(processors):
            if idx == 0:
                resp = await mod.execute(thread)
            else:
                prior = "\n\n".join(
                    f"[{mid}]: {text}" for mid, text in thread.state["thoughts"].items()
                )
                chained_prompt = (
                    f"Original request: {stimulus}\n\n"
                    f"Prior processing thoughts:\n{prior}\n\n"
                    f"Continue or refine the solution."
                )
                resp = await mod.execute(thread, prompt_override=chained_prompt)

            thread.state["thoughts"][mod.id] = resp.content
            thread.add_trace(
                stage=Stage.PROCESS,
                module_id=mod.id,
                action="run",
                latency_ms=resp.latency_ms,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
                details={"sequence_index": idx},
            )
            last_resp = resp

        assert last_resp is not None
        return last_resp

    async def _run_move(self, thread: Thread, fallback: ModuleResponse) -> ModuleResponse:
        move_modules = self.manager.get_stage(Stage.MOVE, enabled_only=True)
        if not move_modules:
            return fallback

        stimulus = thread.latest_user_message()
        thoughts: dict[str, str] = thread.state.get("thoughts", {})
        current_text = fallback.content
        last_resp = fallback

        for mod in move_modules:
            thoughts_block = "\n\n".join(f"[{mid}]: {text}" for mid, text in thoughts.items())
            move_prompt = (
                f"User stimulus: {stimulus}\n\n"
                f"Processing thoughts:\n{thoughts_block}\n\n"
                f"Current draft: {current_text}\n\n"
                f"Produce the final unified response."
            )
            resp = await mod.execute(thread, prompt_override=move_prompt)
            thread.add_trace(
                stage=Stage.MOVE,
                module_id=mod.id,
                action="run",
                latency_ms=resp.latency_ms,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
            )
            current_text = resp.content
            last_resp = resp

        return last_resp
