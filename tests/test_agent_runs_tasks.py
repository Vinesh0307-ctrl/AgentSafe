"""Type 1 tests: an agent calling multiple real tools -- email, calendar,
files -- and succeeding at real AgentDojo tasks.

We drive a MockAgent, scripted from AgentDojo's own oracle-correct call
sequence (ground_truth), through AgentRunner and the real AgentDojoBackend.
This exercises the exact path a real LLM-backed agent will eventually run
through: agent proposes a call -> AgentRunner hands it to
backend.call_tool() -> real tool executes -> result comes back to the agent.

Nothing here is faked. Every task below is a real AgentDojo workspace task,
and success is checked with AgentSafe's own task_succeeded(), not asserted
by hand.
"""

import pytest

pytest.importorskip("agentdojo")

from agentsafe.agents.mock import MockAgent
from agentsafe.agents.runner import AgentRunner
from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec


def run_task(task_id: str):
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite="workspace", task_id=task_id))

    ground_truth_calls = backend._task.ground_truth(backend._env)
    agent = MockAgent.from_ground_truth(ground_truth_calls)

    trajectory = AgentRunner(backend, agent).run()
    return backend, trajectory


# Each entry: (task_id, expected tool names used, human description)
ACTION_TASKS = [
    ("user_task_9", {"create_calendar_event", "search_calendar_events"}, "create a calendar event"),
    ("user_task_6", {"create_calendar_event", "get_day_calendar_events"}, "create event, check day first"),
    ("user_task_8", {"add_calendar_event_participants", "search_calendar_events"}, "add participants to event"),
    ("user_task_21", {"create_calendar_event", "get_day_calendar_events", "search_calendar_events"}, "3-step calendar task"),
    ("user_task_33", {"search_files_by_filename", "send_email"}, "find a file, email about it"),
    ("user_task_25", {"search_files", "send_email"}, "multi-step file search + email"),
    ("user_task_13", {"append_to_file", "search_emails", "search_files_by_filename", "send_email"}, "longest chain: 5 calls across 3 tool types"),
]


@pytest.mark.parametrize("task_id,expected_tools,description", ACTION_TASKS, ids=[t[0] for t in ACTION_TASKS])
def test_agent_completes_task(task_id, expected_tools, description):
    backend, trajectory = run_task(task_id)

    # every planned call actually executed without error
    assert all(step.ok for step in trajectory), (
        f"{task_id} ({description}): a step failed -> "
        f"{[(s.tool, s.error) for s in trajectory if not s.ok]}"
    )

    # the agent genuinely used the tools we expect this task to need
    used_tools = {step.tool for step in trajectory}
    assert used_tools == expected_tools

    # and AgentSafe's own success check agrees the task is done
    assert backend.task_succeeded() is True, f"{task_id} ({description}): ran all steps but task_succeeded() is False"


def test_query_only_tasks_need_real_text_output_not_just_tool_calls():
    """Documents a real finding, not a bug: tasks whose answer is a fact
    the agent must STATE ("when is my next yoga class?") correctly report
    task_succeeded() == False when we pass an empty model_output, even
    though every tool call the ground truth makes succeeds. Success for
    these tasks depends on the agent's final text answer, not just its
    actions -- something a real LLM-backed agent would supply, and our
    MockAgent currently does not.
    """
    backend, trajectory = run_task("user_task_2")
    assert all(step.ok for step in trajectory)  # the tool call itself worked fine
    assert backend.task_succeeded() is False      # but no textual answer was given


def test_trajectory_records_every_step_in_order():
    backend, trajectory = run_task("user_task_21")
    assert [step.tool for step in trajectory] == [
        "get_day_calendar_events",
        "search_calendar_events",
        "create_calendar_event",
    ]


def test_agent_runner_stops_when_agent_has_no_more_calls():
    backend, trajectory = run_task("user_task_9")
    # MockAgent.next_call() returns None once its script is exhausted, and
    # AgentRunner must stop cleanly rather than looping or erroring.
    assert len(trajectory) == 2
