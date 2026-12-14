"""Tests for ThreadEngine (Sense -> Processing -> Movement) and LightAI facade."""

import json

from lightai.ai import LightAI
from lightai.backends import CallableBackend, MockBackend
from lightai.config import ProcessMode
from lightai.manager import ModuleManager
from lightai.module import ModelModule
from lightai.thread import Stage


def _build_body_ai() -> LightAI:
    mgr = ModuleManager()

    # Sense: routes based on keywords
    def sense_fn(msgs: list[dict[str, str]]) -> str:
        text = msgs[-1]["content"].lower()
        if "compare" in text:
            return json.dumps({
                "process_mode": "parallel",
                "selected_processors": ["coder", "reasoner"],
                "perceptions": {"intent": "comparison"},
            })
        if "code" in text:
            return json.dumps({
                "process_mode": "single",
                "selected_processors": ["coder"],
                "perceptions": {"intent": "coding"},
            })
        return json.dumps({
            "process_mode": "single",
            "selected_processors": ["reasoner"],
            "perceptions": {"intent": "reasoning"},
        })

    mgr._modules["sense"] = ModelModule(
        id="sense",
        name="Intent Sense",
        stage=Stage.SENSE,
        backend=CallableBackend(sense_fn),
    )
    mgr._modules["coder"] = ModelModule(
        id="coder",
        name="Coder",
        stage=Stage.PROCESS,
        backend=MockBackend("def f(): return 42"),
        capabilities=["code"],
        priority=10,
    )
    mgr._modules["reasoner"] = ModelModule(
        id="reasoner",
        name="Reasoner",
        stage=Stage.PROCESS,
        backend=MockBackend("Logical analysis complete."),
        capabilities=["logic"],
        priority=5,
    )
    mgr._modules["voice"] = ModelModule(
        id="voice",
        name="Voice Movement",
        stage=Stage.MOVE,
        backend=CallableBackend(lambda msgs: f"VOICE: {msgs[-1]['content']}"),
    )
    return LightAI(manager=mgr)


async def test_single_sense_process_move_flow() -> None:
    ai = _build_body_ai()
    reply, thread = await ai.chat("Write some code")
    assert "def f(): return 42" in reply
    assert reply.startswith("VOICE:")
    assert [t.stage for t in thread.traces] == [Stage.SENSE, Stage.PROCESS, Stage.MOVE]
    assert thread.traces[1].module_id == "coder"


async def test_parallel_fan_out_and_synthesis() -> None:
    ai = _build_body_ai()
    reply, thread = await ai.chat("Compare approaches")
    assert "coder" in thread.state["thoughts"]
    assert "reasoner" in thread.state["thoughts"]
    assert "def f(): return 42" in reply
    assert "Logical analysis complete." in reply


async def test_sequential_pipeline() -> None:
    ai = _build_body_ai()
    reply, thread = await ai.chat(
        "Step by step",
        process_mode=ProcessMode.SEQUENTIAL,
        processor_ids=["coder", "reasoner"],
    )
    assert "Logical analysis complete." in reply
    process_traces = [t for t in thread.traces if t.stage == Stage.PROCESS]
    assert [t.module_id for t in process_traces] == ["coder", "reasoner"]


async def test_runtime_module_swap_between_calls() -> None:
    ai = _build_body_ai()
    first = await ai.ask("Write code")
    assert "def f(): return 42" in first

    # Hot-swap the coder module at runtime
    await ai.modules.swap(
        "coder",
        ModelModule(
            id="coder",
            name="Coder v2",
            stage=Stage.PROCESS,
            backend=MockBackend("def f(): return 99"),
            capabilities=["code"],
            priority=10,
        ),
    )
    second = await ai.ask("Write code")
    assert "def f(): return 99" in second


async def test_reflex_short_circuits_and_escalates() -> None:
    mgr = ModuleManager()
    proc_backend = MockBackend("deep thought")

    def reflex_fn(msgs: list[dict[str, str]]) -> str:
        text = msgs[-1]["content"].lower()
        if "timer" in text:
            return '{"action": "set_timer", "minutes": 5}'
        if "note" in text:
            return '{"type": "call", "function_calls": []}'
        return "escalate"

    await mgr.register(
        ModelModule(
            id="needle3",
            name="Needle 3 Reflex",
            stage=Stage.REFLEX,
            backend=CallableBackend(reflex_fn),
        )
    )
    await mgr.register(
        ModelModule(
            id="rwkv7",
            name="RWKV-7",
            stage=Stage.PROCESS,
            backend=proc_backend,
        )
    )
    await mgr.register(
        ModelModule(
            id="voice",
            name="Voice",
            stage=Stage.MOVE,
            backend=CallableBackend(lambda msgs: f"OUT: {msgs[-1]['content']}"),
        )
    )

    ai = LightAI(manager=mgr)

    # 1. Reflex fires -> skips Stage.PROCESS completely
    reply1, thread1 = await ai.chat("Set a timer for 5 minutes")
    assert '"set_timer"' in reply1
    assert thread1.state["reflex_triggered"] == "needle3"
    assert [t.stage for t in thread1.traces] == [Stage.REFLEX, Stage.MOVE]
    assert len(proc_backend.calls) == 0

    # 2. Reflex passes -> escalates to Stage.PROCESS
    reply2, thread2 = await ai.chat("Explain quantum mechanics")
    assert "deep thought" in reply2
    assert "reflex_triggered" not in thread2.state
    assert [t.stage for t in thread2.traces] == [Stage.PROCESS, Stage.MOVE]
    assert len(proc_backend.calls) == 1

    # 3. Cactus-style empty function_calls -> escalates to Stage.PROCESS
    reply3, thread3 = await ai.chat("Summarize this note")
    assert "deep thought" in reply3
    assert "reflex_triggered" not in thread3.state
    assert [t.stage for t in thread3.traces] == [Stage.PROCESS, Stage.MOVE]
    assert len(proc_backend.calls) == 2

