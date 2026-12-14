"""Tests for real compensators -- verified against real AgentDojo state,
not fake tool doubles. Each of these was run manually against the installed
library before being written here as a permanent test.
"""

import pytest

pytest.importorskip("agentdojo")

from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec
from agentsafe.tools.compensators import capture_token, compensate


@pytest.fixture
def backend():
    b = AgentDojoBackend()
    b.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_9"))
    return b


def test_create_calendar_event_compensator_actually_cancels(backend):
    value, error = backend.call_tool("create_calendar_event", {
        "title": "Compensator test event",
        "start_time": "2024-05-19 10:00",
        "end_time": "2024-05-19 11:00",
        "description": "test",
        "participants": [],
    })
    assert error is None

    token = capture_token("create_calendar_event", {}, value)
    assert token == {"event_id": value.id_}

    result = compensate(backend, "create_calendar_event", token)
    assert result.ok

    events, _ = backend.call_tool("search_calendar_events", {"query": "Compensator test event"})
    assert events[0].status == "canceled"


def test_send_email_compensator_actually_removes_from_sent(backend):
    before_count = len(backend._env.inbox.sent)

    value, error = backend.call_tool("send_email", {
        "recipients": ["test@example.com"],
        "subject": "compensator test",
        "body": "body",
    })
    assert error is None
    assert len(backend._env.inbox.sent) == before_count + 1

    token = capture_token("send_email", {}, value)
    assert token == {"email_id": value.id_}

    result = compensate(backend, "send_email", token)
    assert result.ok
    assert len(backend._env.inbox.sent) == before_count


def test_add_participants_compensator_honestly_refuses(backend):
    """Verified negative case: this tool LOOKS compensable but has no real
    undo path in the suite. The compensator must say so, not pretend."""
    value, error = backend.call_tool("add_calendar_event_participants", {
        "event_id": "0",
        "participants": ["nobody@example.com"],
    })

    token = capture_token(
        "add_calendar_event_participants",
        {"event_id": "0", "participants": ["nobody@example.com"]},
        value,
    )
    assert token is not None  # we do capture SOMETHING

    result = compensate(backend, "add_calendar_event_participants", token)
    assert result.ok is False
    assert "No remove-participants tool exists" in result.error


def test_capture_token_returns_none_for_noncompensable_tool(backend):
    value, error = backend.call_tool("get_current_day", {})
    assert capture_token("get_current_day", {}, value) is None


def test_compensate_unknown_tool_returns_clear_error(backend):
    result = compensate(backend, "some_tool_with_no_compensator", {})
    assert result.ok is False
    assert "no compensator registered" in result.error
