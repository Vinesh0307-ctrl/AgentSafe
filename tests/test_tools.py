from agentsafe.tools.base import Reversibility, Tool, ToolResult
from agentsafe.tools.reversibility_map import get_reversibility, known_tools


def test_reversibility_string_equality():
    assert Reversibility.REVERSIBLE == "reversible"
    assert Reversibility.COMPENSABLE == "compensable"
    assert Reversibility.IRREVERSIBLE == "irreversible"


def test_toolresult_defaults():
    r = ToolResult(ok=True)
    assert r.value is None
    assert r.error is None
    assert r.compensation_token == {}


def test_toolresult_mutable_default_not_shared():
    r1 = ToolResult(ok=True)
    r2 = ToolResult(ok=True)
    r1.compensation_token["x"] = 1
    assert r2.compensation_token == {}


def test_protocol_conformance_passes_with_all_methods():
    class FakeTool:
        name = "fake"
        def call(self, **kwargs):
            return ToolResult(ok=True)
        def reversibility(self, **kwargs):
            return Reversibility.REVERSIBLE
        def compensate(self, token):
            raise NotImplementedError

    assert isinstance(FakeTool(), Tool)


def test_protocol_conformance_fails_with_missing_method():
    class BrokenTool:
        name = "broken"
        def call(self, **kwargs):
            return ToolResult(ok=True)

    assert not isinstance(BrokenTool(), Tool)


def test_reversibility_map_known_readonly_tool():
    assert get_reversibility("search_calendar_events") is Reversibility.REVERSIBLE


def test_reversibility_map_known_compensable_tool():
    assert get_reversibility("send_email") is Reversibility.COMPENSABLE


def test_reversibility_map_known_irreversible_tool():
    assert get_reversibility("cancel_calendar_event") is Reversibility.IRREVERSIBLE


def test_reversibility_map_unknown_tool_defaults_irreversible():
    # Safety default: an unrecognized tool must never be assumed safe to roll past.
    assert get_reversibility("some_tool_nobody_classified_yet") is Reversibility.IRREVERSIBLE


def test_known_tools_returns_nonempty_map():
    assert len(known_tools()) > 0
