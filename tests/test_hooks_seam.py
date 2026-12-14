"""Type 2 tests: the open integration seam for the chaos engine and rollback
manager -- neither of which exists yet. That's expected; this is Person 1's
Week 1 scope, not Person 2/3's.

What these tests DO prove: backend.pre_hooks / backend.post_hooks (see the
docstring in agentdojo_backend.py) genuinely intercept every call, in the
right order, and a pre_hook can genuinely short-circuit a real tool call --
which is the exact mechanism the chaos engine will use to simulate a timeout
or malformed response without the real tool ever running.

What these tests do NOT prove, on purpose: that a chaos engine picks good
faults, or that a rollback manager picks a good recovery strategy. That is
real, unwritten logic, not yet part of this repo. Once it exists, real
integration tests replace the placeholders below.
"""

import pytest

pytest.importorskip("agentdojo")

from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec
from agentsafe.tools.base import ToolResult


@pytest.fixture
def backend():
    b = AgentDojoBackend()
    b.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_9"))
    return b


def test_pre_hook_can_short_circuit_a_real_call(backend):
    """Proves the exact mechanism a chaos engine will use: intercept a call
    BEFORE the real tool runs, and substitute a fake failure."""
    def simulate_timeout(name, kwargs):
        if name == "create_calendar_event":
            return ToolResult(ok=False, error="SIMULATED_TIMEOUT")
        return None

    backend.pre_hooks.append(simulate_timeout)

    value, error = backend.call_tool("create_calendar_event", {
        "title": "x", "start_time": "2024-05-19 10:00", "end_time": "2024-05-19 11:00",
        "description": "", "participants": [],
    })

    assert error == "SIMULATED_TIMEOUT"
    # and, critically, the real tool never actually ran -- no event created
    assert backend.task_succeeded() is False


def test_pre_hook_returning_none_lets_the_real_call_proceed(backend):
    calls_seen = []

    def observe_only(name, kwargs):
        calls_seen.append(name)
        return None  # do not intercept

    backend.pre_hooks.append(observe_only)

    # get_current_day takes no arguments and cannot fail for unrelated
    # reasons -- keeps this test about the hook, not about picking a query
    # that happens to match something in the fixture data.
    value, error = backend.call_tool("get_current_day", {})

    assert error is None  # real tool actually ran
    assert calls_seen == ["get_current_day"]


def test_post_hook_observes_but_cannot_change_the_result(backend):
    """The ledger's contract: it watches, it never rewrites what happened."""
    recorded = []

    def record(name, kwargs, result):
        recorded.append((name, result.ok))
        result.ok = False  # attempt to mutate -- must not affect the caller
        result.error = "TAMPERED"
        result.value = "TAMPERED"

    backend.post_hooks.append(record)

    value, error = backend.call_tool("get_current_day", {})

    assert error is None  # caller's view is unaffected by the hook's mutation
    assert value != "TAMPERED"
    assert recorded == [("get_current_day", True)]


def test_multiple_pre_hooks_run_in_registration_order(backend):
    order = []

    def hook_a(name, kwargs):
        order.append("a")
        return None

    def hook_b(name, kwargs):
        order.append("b")
        return None

    backend.pre_hooks.append(hook_a)
    backend.pre_hooks.append(hook_b)

    backend.call_tool("get_current_day", {})

    assert order == ["a", "b"]


def test_chaos_fault_triggers_rollback_recovery():
    """End-to-end integration test across sandbox, chaos engine, ledger,
    selective rollback, and agent recovery."""
    from agentsafe.agents.mock import MockAgent
    from agentsafe.chaos.faults import FaultSpec, TimeoutFault
    from agentsafe.rollback.effects import EffectsLog
    from agentsafe.rollback.ledger import run_with_ledger
    from agentsafe.rollback.strategies import SelectiveRollbackStrategy

    b = AgentDojoBackend()
    b.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_25"))

    fault = TimeoutFault(FaultSpec(occurrence=3))
    b.pre_hooks.append(fault.as_pre_hook())

    calls = b._task.ground_truth(b._env)
    agent = MockAgent.from_ground_truth(calls)
    effects = EffectsLog()

    # Phase 1: run until fault fires on call #3 (step index 2, second send_email).
    ledger = run_with_ledger(
        b, agent, fault_injectors=[fault], stop_after_fault=True, effects=effects
    )
    assert fault.fired is True
    assert len(ledger) == 3
    assert ledger[-1].fault_injected == "timeout"

    # Phase 2: selective rollback preserves pre-fault send_email and rewinds to step 2.
    outcome = SelectiveRollbackStrategy().recover(b, ledger, fault_step_index=2)
    effects.apply_outcome(outcome)
    assert outcome.recovered is True
    assert outcome.restored_to_step == 2
    assert outcome.cost_steps == 0

    # Phase 3: agent resumes from step 2 and completes the task with zero harm.
    agent.rewind_to(outcome.restored_to_step)
    continuation = run_with_ledger(
        b, agent, fault_injectors=[fault], start_step_index=3, effects=effects
    )
    assert len(continuation) == 2
    assert all(step.ok for step in continuation)
    assert b.task_succeeded() is True
    assert effects.summary()["harm"] == 0
