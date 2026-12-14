"""Tests for EffectsLog, ledger execution, and rollback strategies."""

import pytest

pytest.importorskip("agentdojo")

from agentsafe.agents.mock import MockAgent
from agentsafe.chaos.faults import (
    FaultSpec,
    MalformedResponseFault,
    TimeoutFault,
)
from agentsafe.experiment.runner import run_one
from agentsafe.rollback.base import RollbackOutcome
from agentsafe.rollback.effects import EffectsLog
from agentsafe.rollback.ledger import LedgerEntry, run_with_ledger
from agentsafe.rollback.strategies import (
    FullRestartStrategy,
    NaiveRestoreStrategy,
    NoRollbackStrategy,
    SelectiveRollbackStrategy,
)
from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec
from agentsafe.tools.base import Reversibility


def test_effects_log_distinguishes_external_visibility_and_duplicates():
    log = EffectsLog()
    log.record(0, "create_calendar_event", {"title": "A"}, Reversibility.COMPENSABLE)
    log.record(1, "send_email", {"to": "x@y.com"}, Reversibility.COMPENSABLE)
    log.record(2, "create_file", {"filename": "f.txt"}, Reversibility.IRREVERSIBLE)

    # Compensating create_calendar_event removes its real-world effect, whereas
    # send_email stays externally visible and snapshot-restoring create_file leaves an irreversible orphan.
    log.apply_outcome(
        RollbackOutcome(
            strategy="test",
            recovered=True,
            restored_to_step=2,
            compensated_steps=[0, 1],
            snapshot_restored=True,
        )
    )
    # Re-running send_email creates a duplicate real-world effect.
    log.record(3, "send_email", {"to": "x@y.com"}, Reversibility.COMPENSABLE)

    summary = log.summary()
    assert summary["orphaned_effects"] == 2  # send_email (step 1) + create_file (step 2)
    assert summary["irreversible_orphans"] == 1
    assert summary["duplicate_effects"] == 1
    assert summary["harm"] == 3


def test_selective_rollback_preserves_prior_send_email_on_transport_fault():
    res = run_one("user_task_25", TimeoutFault, SelectiveRollbackStrategy(), occurrence=3)
    assert res.crashed is False
    assert res.fault_fired is True
    assert res.recovered is True
    assert res.task_succeeded_after_recovery is True
    assert res.state_matches_clean_run is True
    assert res.cost_steps == 0
    assert res.harm == 0


def test_selective_rollback_recovers_reversible_data_fault_after_irreversible_step():
    # user_task_13: step 2 is append_to_file (irreversible), step 3 is search_files_by_filename (reversible).
    res = run_one("user_task_13", MalformedResponseFault, SelectiveRollbackStrategy(), occurrence=4)
    assert res.crashed is False
    assert res.fault_fired is True
    assert res.fault_tool == "search_files_by_filename"
    assert res.recovered is True
    assert res.irreversible_barrier_hit is False
    assert res.task_succeeded_after_recovery is True
    assert res.cost_steps == 0


def test_selective_rollback_falls_back_to_step_snapshot_when_id_garbled():
    # user_task_6 step 1 is create_calendar_event; MalformedResponseFault garbles id_ so compensator fails.
    res = run_one("user_task_6", MalformedResponseFault, SelectiveRollbackStrategy(), occurrence=2)
    assert res.crashed is False
    assert res.fault_fired is True
    assert res.recovered is True
    assert res.task_succeeded_after_recovery is True
    assert res.state_matches_clean_run is True
    assert res.cost_steps == 0


def test_selective_rollback_compensates_live_when_token_intact():
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_9"))
    calls = backend._task.ground_truth(backend._env)
    agent = MockAgent.from_ground_truth(calls)
    ledger = run_with_ledger(backend, agent)

    # Fault at step 1 (create_calendar_event) with intact returned CalendarEvent.
    outcome = SelectiveRollbackStrategy().recover(backend, ledger, fault_step_index=1)
    assert outcome.recovered is True
    assert outcome.compensations_applied == ["create_calendar_event"]
    assert outcome.compensated_steps == [1]
    assert outcome.snapshot_restored is False
    assert outcome.restored_to_step == 1


def test_selective_rollback_hits_irreversible_barrier_on_irreversible_fault_step():
    # user_task_32 step 1 is create_file (irreversible).
    res = run_one("user_task_32", MalformedResponseFault, SelectiveRollbackStrategy(), occurrence=2)
    assert res.crashed is False
    assert res.fault_fired is True
    assert res.fault_tool == "create_file"
    assert res.recovered is False
    assert res.irreversible_barrier_hit is True


def test_selective_rollback_delayed_detection_walks_back_to_fault_step():
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_9"))
    snap0 = backend.snapshot()
    _, err = backend.call_tool("search_calendar_events", {"query": "Introductory meeting"})
    assert err is None
    snap1 = backend.snapshot()
    ev, err = backend.call_tool(
        "create_calendar_event",
        {
            "title": "Temp Event",
            "start_time": "2024-05-19 10:00",
            "end_time": "2024-05-19 11:00",
            "description": "",
            "participants": [],
        },
    )
    assert err is None
    snap2 = backend.snapshot()

    ledger = [
        LedgerEntry(0, "search_calendar_events", {}, True, [], None, None, Reversibility.REVERSIBLE, snap0),
        LedgerEntry(1, "create_calendar_event", {}, True, ev, None, None, Reversibility.COMPENSABLE, snap1),
        LedgerEntry(2, "get_current_day", {}, True, "2024-05-15", None, None, Reversibility.REVERSIBLE, snap2),
    ]

    # Fault occurred at step 0, detected after step 2: step 1 must be compensated, step 2 skipped.
    outcome = SelectiveRollbackStrategy().recover(backend, ledger, fault_step_index=0)
    assert outcome.recovered is True
    assert outcome.restored_to_step == 0
    assert outcome.compensations_applied == ["create_calendar_event"]
    assert outcome.compensated_steps == [1]
    assert outcome.snapshot_restored is False
    assert outcome.cost_steps == 2


def test_strategies_handle_empty_ledger_gracefully():
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_9"))
    for strat in (FullRestartStrategy(), NaiveRestoreStrategy(), SelectiveRollbackStrategy()):
        out = strat.recover(backend, [], 0)
        assert out.recovered is False
    assert NoRollbackStrategy().recover(backend, [], 0).retry_only is True
