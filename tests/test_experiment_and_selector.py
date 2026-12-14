"""Tests for experiment helpers, ML StrategySelector, LLMAgent fallback, and CLI chaos/rollback."""

import pytest

pytest.importorskip("agentdojo")

from agentsafe.agents.llm_agent import (
    LLMAgent,
    LLMFinalAnswer,
    LLMToolCall,
    fallback_chat_fn,
    tool_specs_from_backend,
)
from agentsafe.chaos.faults import FaultSpec, TimeoutFault
from agentsafe.cli import main as cli_main
from agentsafe.experiment.runner import classify_task, default_occurrence_for
from agentsafe.rollback.ledger import run_with_ledger
from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec
from agentsafe.selector import FEATURE_KEYS, StrategySelector, features_from_context


def test_classify_task_and_default_occurrence():
    assert classify_task(["search_emails", "send_email"]) == "email"
    assert classify_task(["get_current_day", "create_calendar_event"]) == "calendar"
    assert classify_task(["search_files", "send_email"]) == "mixed"
    assert classify_task(["unknown_tool"]) == "other"
    assert default_occurrence_for(2) == 2
    assert default_occurrence_for(5) == 3


def test_fallback_chat_fn_switches_provider_and_cools_down_failing_provider():
    calls = []

    def bad_primary(prompt, tools, trajectory):
        calls.append("primary")
        raise RuntimeError("primary down")

    def good_secondary(prompt, tools, trajectory):
        calls.append("secondary")
        return LLMFinalAnswer(text="ok")

    chat = fallback_chat_fn(bad_primary, good_secondary)
    res1 = chat("hi", [], [])
    res2 = chat("hi", [], [])

    assert isinstance(res1, LLMFinalAnswer) and res1.text == "ok"
    assert isinstance(res2, LLMFinalAnswer) and res2.text == "ok"
    # Primary tried once, cooled down, then skipped on second call.
    assert calls == ["primary", "secondary", "secondary"]


def test_llm_agent_rewind_preserves_prior_step_results():
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_9"))

    turns = {"n": 0}

    def chat_fn(prompt, tools, trajectory):
        turns["n"] += 1
        if turns["n"] == 1:
            return LLMToolCall(tool="get_current_day", kwargs={})
        if turns["n"] == 2:
            return LLMToolCall(tool="search_calendar_events", kwargs={"query": "Introductory meeting"})
        return LLMFinalAnswer(text="done")

    agent = LLMAgent(backend.user_prompt(), tool_specs_from_backend(backend), chat_fn)
    c1 = agent.next_call()
    v1, e1 = backend.call_tool(c1.tool, c1.kwargs)
    c2 = agent.next_call(last_result_ok=e1 is None, last_result_value=v1, last_result_error=e1)
    assert c2.tool == "search_calendar_events"

    # Rewind back to step 1 (keeping step 0 with its real value).
    agent.rewind_to(1)
    assert len(agent.trajectory) == 1
    assert agent.trajectory[0]["value"] == v1

    # Calling next_call() with default empty args (as after rewind) must NOT wipe step 0's value.
    c3 = agent.next_call()
    assert c3 is None
    assert agent.trajectory[0]["value"] == v1


def test_selector_features_train_choose_and_roundtrip(tmp_path):
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_9"))
    fault = TimeoutFault(FaultSpec(occurrence=2))
    backend.pre_hooks.append(fault.as_pre_hook())

    from agentsafe.agents.mock import MockAgent

    agent = MockAgent.from_ground_truth(backend._task.ground_truth(backend._env))
    ledger = run_with_ledger(backend, agent, fault_injectors=[fault], stop_after_fault=True)

    feats = features_from_context("calendar", 2, fault, 2, ledger)
    assert set(feats.keys()) == set(FEATURE_KEYS)

    other_feats = dict(feats, fault_type="malformed_response", fault_family="data", fault_tool="send_email")
    selector = StrategySelector.train(
        [feats, feats, other_feats, other_feats],
        ["no_rollback", "no_rollback", "selective_rollback", "selective_rollback"],
    )
    chosen, conf = selector.choose(feats)
    assert chosen == "no_rollback"
    assert conf > 0.5

    model_path = tmp_path / "selector.joblib"
    selector.save(str(model_path))
    loaded = StrategySelector.load(str(model_path))
    assert loaded.choose(other_feats)[0] == "selective_rollback"


def test_cli_run_with_fault_and_selective_rollback(capsys):
    code = cli_main(
        [
            "run",
            "--suite",
            "workspace",
            "--task",
            "user_task_25",
            "--fault",
            "timeout",
            "--occurrence",
            "3",
            "--strategy",
            "selective_rollback",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "FAULT INJECTED" in out
    assert "recovery (selective_rollback): recovered=True" in out
    assert "task_succeeded: True" in out
