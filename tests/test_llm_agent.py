"""Tests for the provider-agnostic LLM agent scaffold.

Uses FakeChatFn -- a deterministic stand-in for a real provider -- to prove
LLMAgent and AgentRunner compose correctly and can drive a real AgentDojo
task to completion via the ChatFn interface. This is the same interface a
real anthropic_chat_fn/openai_chat_fn would satisfy; only the decision logic
inside the function differs.
"""

import pytest

pytest.importorskip("agentdojo")

from agentsafe.agents.llm_agent import LLMAgent, LLMFinalAnswer, LLMToolCall, tool_specs_from_backend
from agentsafe.agents.runner import AgentRunner
from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec


def make_fake_chat_fn(plan: list[LLMToolCall]):
    """A deterministic ChatFn: replays a fixed plan, then gives a final
    answer once the plan is exhausted. Stands in for what a real LLM
    provider would decide, without needing any real API call.
    """
    state = {"i": 0}

    def chat_fn(prompt, tools, trajectory):
        if state["i"] < len(plan):
            action = plan[state["i"]]
            state["i"] += 1
            return action
        return LLMFinalAnswer(text="done")

    return chat_fn


def test_tool_specs_from_backend_reflects_real_tools():
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_9"))

    specs = tool_specs_from_backend(backend)
    names = {s.name for s in specs}
    assert "send_email" in names
    assert "create_calendar_event" in names


def test_llm_agent_drives_a_real_task_to_completion():
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_9"))

    ground_truth = backend._task.ground_truth(backend._env)
    plan = [LLMToolCall(tool=c.function, kwargs=c.args) for c in ground_truth]

    agent = LLMAgent(
        prompt=backend.user_prompt(),
        tools=tool_specs_from_backend(backend),
        chat_fn=make_fake_chat_fn(plan),
    )

    trajectory = AgentRunner(backend, agent).run()

    assert len(trajectory) == len(plan)
    assert all(step.ok for step in trajectory)
    assert backend.task_succeeded() is True


def test_llm_agent_stops_after_final_answer():
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_9"))

    agent = LLMAgent(
        prompt=backend.user_prompt(),
        tools=tool_specs_from_backend(backend),
        chat_fn=make_fake_chat_fn([]),  # gives a final answer immediately
    )

    trajectory = AgentRunner(backend, agent).run()
    assert trajectory == []
    assert agent.final_answer == "done"


def test_llm_agent_respects_max_steps():
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_9"))

    # a chat_fn that never stops proposing calls
    def infinite_chat_fn(prompt, tools, trajectory):
        return LLMToolCall(tool="get_current_day", kwargs={})

    agent = LLMAgent(
        prompt=backend.user_prompt(),
        tools=tool_specs_from_backend(backend),
        chat_fn=infinite_chat_fn,
        max_steps=3,
    )

    trajectory = AgentRunner(backend, agent).run(max_steps=100)
    assert len(trajectory) == 3
