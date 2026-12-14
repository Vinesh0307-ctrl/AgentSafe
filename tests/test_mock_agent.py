from agentsafe.agents.mock import MockAgent, ScriptedCall


def test_empty_script_returns_none_immediately():
    agent = MockAgent([])
    assert agent.next_call() is None


def test_sequential_calls_advance_cursor():
    agent = MockAgent([ScriptedCall("a"), ScriptedCall("b"), ScriptedCall("c")])
    assert [agent.next_call().tool for _ in range(3)] == ["a", "b", "c"]
    assert agent.next_call() is None


def test_step_property_reflects_cursor():
    agent = MockAgent([ScriptedCall("a"), ScriptedCall("b")])
    assert agent.step == 0
    agent.next_call()
    assert agent.step == 1


def test_rewind_to_middle():
    agent = MockAgent([ScriptedCall("a"), ScriptedCall("b"), ScriptedCall("c")])
    agent.rewind_to(1)
    assert agent.next_call().tool == "b"


def test_rewind_negative_clamps_to_zero():
    agent = MockAgent([ScriptedCall("a")])
    agent.rewind_to(-5)
    assert agent.step == 0


def test_reset_clears_cursor():
    agent = MockAgent([ScriptedCall("a"), ScriptedCall("b")])
    agent.next_call()
    agent.reset()
    assert agent.step == 0


def test_kwargs_pass_through():
    agent = MockAgent([ScriptedCall("send_email", kwargs={"to": "a@b.com"})])
    assert agent.next_call().kwargs == {"to": "a@b.com"}


def test_error_branch_triggers_on_failure():
    fallback = ScriptedCall("retry")
    agent = MockAgent([ScriptedCall("write", on_error=fallback)])
    assert agent.next_call(last_result_ok=False).tool == "retry"


def test_error_branch_respects_max_retries():
    fallback = ScriptedCall("retry")
    agent = MockAgent([ScriptedCall("write", on_error=fallback)], max_retries=2)
    assert agent.next_call(last_result_ok=False).tool == "retry"
    assert agent.next_call(last_result_ok=False).tool == "retry"
    assert agent.next_call(last_result_ok=False).tool == "write"


def test_from_ground_truth_builds_matching_script():
    class FakeCall:
        def __init__(self, function, args):
            self.function = function
            self.args = args

    calls = [FakeCall("search_x", {"q": "1"}), FakeCall("create_y", {"z": "2"})]
    agent = MockAgent.from_ground_truth(calls)
    assert agent.next_call().tool == "search_x"
    assert agent.next_call().tool == "create_y"
