"""Tests for chaos fault injectors (transport and data faults)."""

import pytest
from pydantic import BaseModel

from agentsafe.chaos.faults import (
    AmbiguousResultFault,
    DroppedConnectionFault,
    FaultSpec,
    MalformedResponseFault,
    PartialDataFault,
    TimeoutFault,
    UnreliableToolFault,
)
from agentsafe.tools.base import ToolResult


class _FakeItem(BaseModel):
    id_: str
    title: str


@pytest.mark.parametrize(
    "fault_cls,expected_name,marker",
    [
        (TimeoutFault, "timeout", "SIMULATED_TIMEOUT"),
        (DroppedConnectionFault, "dropped_connection", "SIMULATED_DROPPED_CONNECTION"),
        (UnreliableToolFault, "unreliable_tool", "SIMULATED_UNRELIABLE_TOOL"),
    ],
)
def test_transport_faults_fire_once_at_occurrence(fault_cls, expected_name, marker):
    fault = fault_cls(FaultSpec(occurrence=2))
    hook = fault.as_pre_hook()

    assert hook("search_files", {}) is None
    assert fault.fired is False

    res = hook("send_email", {})
    assert res is not None
    assert res.ok is False
    assert marker in res.error
    assert res.fault_injected == expected_name
    assert fault.fired is True

    # Fires only once: subsequent calls pass through.
    assert hook("send_email", {}) is None


def test_transport_fault_targets_specific_tool():
    fault = TimeoutFault(FaultSpec(tool_name="send_email", occurrence=1))
    hook = fault.as_pre_hook()

    assert hook("search_files", {}) is None
    assert fault.fired is False

    res = hook("send_email", {})
    assert res is not None and res.ok is False
    assert fault.fired is True


def test_malformed_response_garbles_model_and_stays_armed_on_uncorruptible():
    fault = MalformedResponseFault(FaultSpec(occurrence=1))
    hook = fault.as_mutate_hook()

    # Plain string cannot be corrupted, so the fault stays armed.
    assert hook("get_current_day", {}, ToolResult(ok=True, value="2024-05-15")) is None
    assert fault.fired is False

    # Failed tool results are left alone.
    assert hook("send_email", {}, ToolResult(ok=False, error="boom")) is None
    assert fault.fired is False

    item = _FakeItem(id_="42", title="Meeting")
    corrupted = hook("create_calendar_event", {}, ToolResult(ok=True, value=item))
    assert corrupted is not None
    assert corrupted.ok is True
    assert corrupted.fault_injected == "malformed_response"
    assert "###CORRUPTED###" in corrupted.value["id_"]
    assert fault.fired is True


def test_ambiguous_result_clones_variants_only_on_nonempty_model_lists():
    fault = AmbiguousResultFault(FaultSpec(occurrence=1))
    hook = fault.as_mutate_hook()

    assert hook("create_calendar_event", {}, ToolResult(ok=True, value=_FakeItem(id_="1", title="A"))) is None
    assert hook("search_files", {}, ToolResult(ok=True, value=[])) is None
    assert fault.fired is False

    items = [_FakeItem(id_="10", title="Yoga")]
    corrupted = hook("search_calendar_events", {}, ToolResult(ok=True, value=items))
    assert corrupted is not None
    assert len(corrupted.value) == 3
    assert corrupted.value[0].id_ == "10"
    assert corrupted.value[1].id_ == "10-variant-0"
    assert corrupted.value[2].id_ == "10-variant-1"
    assert fault.fired is True


def test_partial_data_truncates_multi_item_list_or_blanks_single_model():
    fault_list = PartialDataFault(FaultSpec(occurrence=1))
    hook_list = fault_list.as_mutate_hook()
    items = [_FakeItem(id_="1", title="A"), _FakeItem(id_="2", title="B")]
    truncated = hook_list("search_files", {}, ToolResult(ok=True, value=items))
    assert truncated is not None
    assert len(truncated.value) == 1
    assert fault_list.fired is True

    fault_single = PartialDataFault(FaultSpec(occurrence=1))
    hook_single = fault_single.as_mutate_hook()
    blanked = hook_single("create_calendar_event", {}, ToolResult(ok=True, value=_FakeItem(id_="9", title="X")))
    assert blanked is not None
    assert blanked.value["id_"] == ""
    assert fault_single.fired is True
