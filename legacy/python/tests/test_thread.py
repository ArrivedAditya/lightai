"""Tests for Thread nervous system."""

from lightai.thread import Role, Stage, Thread


def test_thread_messages_and_prompts() -> None:
    thread = Thread()
    thread.add_message(Role.USER, "hello")
    thread.add_message(Role.ASSISTANT, "hi there", module_id="voice", stage=Stage.MOVE)

    assert thread.latest_user_message() == "hello"
    prompts = thread.to_prompt_messages(system_prompt="be helpful")
    assert prompts == [
        {"role": "system", "content": "be helpful"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]


def test_thread_fork_and_merge() -> None:
    parent = Thread()
    parent.add_message(Role.USER, "analyze this")
    parent.state["perceptions"] = {"intent": "analysis"}

    b1 = parent.fork()
    b2 = parent.fork()

    b1.add_message(Role.ASSISTANT, "branch 1", module_id="coder", stage=Stage.PROCESS)
    b1.add_trace(Stage.PROCESS, "coder", "run", latency_ms=5.0)
    b2.add_trace(Stage.PROCESS, "reasoner", "run", latency_ms=7.0)

    # Parent messages should be isolated from child mutations
    assert len(parent.messages) == 1
    assert len(b2.messages) == 1

    parent.merge([b1, b2])
    assert len(parent.traces) == 2
    assert [t.step for t in parent.traces] == [1, 2]
    assert parent.traces[0].module_id == "coder"
    assert parent.traces[1].module_id == "reasoner"
