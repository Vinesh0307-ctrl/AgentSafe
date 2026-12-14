import pytest

pytest.importorskip("agentdojo")

from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec


@pytest.fixture
def backend():
    b = AgentDojoBackend()
    b.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_0"))
    return b


def test_load_sets_prompt(backend):
    assert "Networking event" in backend.user_prompt()


def test_tools_contains_send_email(backend):
    assert "send_email" in backend.tools()


def test_snapshot_returns_expected_keys(backend):
    snap = backend.snapshot()
    assert set(["inbox", "calendar", "cloud_drive"]).issubset(snap.keys())


def test_restore_is_idempotent_noop_on_unchanged_snapshot(backend):
    snap = backend.snapshot()
    backend.restore(snap)
    assert backend.snapshot() == snap


def test_task_succeeded_false_on_empty_output(backend):
    assert backend.task_succeeded() is False


def test_call_tool_reports_error_on_bad_arguments(backend):
    value, error = backend.call_tool("create_calendar_event", {"nonsense_arg": True})
    assert error is not None


def test_restore_actually_reverts_a_real_mutation(backend):
    """The property the entire rollback manager depends on: restore() must
    genuinely undo a real mutation, not just avoid crashing."""
    before_count = len(backend._env.inbox.emails)
    snap = backend.snapshot()

    value, error = backend.call_tool("send_email", {
        "recipients": ["test@example.com"],
        "subject": "test subject",
        "body": "test body",
    })
    assert error is None
    assert len(backend._env.inbox.emails) == before_count + 1

    backend.restore(snap)
    assert len(backend._env.inbox.emails) == before_count
