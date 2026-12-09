"""Tests for ModuleManager runtime hot-swapping."""

import pytest

from lightai.backends import MockBackend
from lightai.manager import ModuleManager
from lightai.module import ModelModule
from lightai.thread import Stage


async def test_runtime_register_swap_toggle_unregister() -> None:
    mgr = ModuleManager()
    mod_a = ModelModule(
        id="coder",
        name="Coder v1",
        stage=Stage.PROCESS,
        backend=MockBackend("v1"),
        priority=5,
    )
    mod_b = ModelModule(
        id="general",
        name="General",
        stage=Stage.PROCESS,
        backend=MockBackend("gen"),
        priority=10,
    )
    await mgr.register(mod_a)
    await mgr.register(mod_b)

    # Priority ordering: general (10) before coder (5)
    assert [m.id for m in mgr.get_stage(Stage.PROCESS)] == ["general", "coder"]

    # Disable general
    await mgr.disable("general")
    assert [m.id for m in mgr.get_stage(Stage.PROCESS)] == ["coder"]
    await mgr.enable("general")
    assert len(mgr.get_stage(Stage.PROCESS)) == 2

    # Hot-swap coder at runtime
    mod_a_v2 = ModelModule(
        id="coder",
        name="Coder v2",
        stage=Stage.PROCESS,
        backend=MockBackend("v2"),
        priority=20,
    )
    old = await mgr.swap("coder", mod_a_v2)
    assert old.name == "Coder v1"
    assert mgr.get("coder").name == "Coder v2"
    assert [m.id for m in mgr.get_stage(Stage.PROCESS)] == ["coder", "general"]

    # Unregister
    await mgr.unregister("general")
    assert not mgr.has("general")

    with pytest.raises(KeyError):
        await mgr.swap("missing", mod_a_v2)
