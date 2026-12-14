"""AgentDojo sandbox backend.

Everything in this file is verified against a real, installed AgentDojo.
The one open architectural seam -- pre_hooks / post_hooks on call_tool -- is
where the chaos engine and the side-effect ledger will attach later. Both are
lists of plain callables; nothing about them requires Person 2 or Person 3 to
understand AgentDojo internals.

    agent decides to call a tool
              |
              v
       call_tool(name, kwargs)
              |
              +--> pre_hooks   (chaos engine: can return a fake ToolResult
              |                 to short-circuit execution -- e.g. simulate
              |                 a timeout without the real tool ever running)
              |
              +--> real AgentDojo tool executes, via FunctionsRuntime
              |
              +--> post_hooks  (ledger: observes what happened, records it;
              |                 never allowed to change the outcome)
              |
              v
       (value, error) returned to caller
"""

from __future__ import annotations

import copy
from typing import Any, Callable

from agentsafe.sandbox.base import TaskSpec
from agentsafe.tools.base import ToolResult

# A pre-hook can return a ToolResult to short-circuit the real call, or None
# to let it proceed normally.
PreHook = Callable[[str, dict[str, Any]], "ToolResult | None"]
# A mutate-hook sees the REAL result after real execution, and can return a
# replacement ToolResult to corrupt it, or None to leave it untouched.
MutateHook = Callable[[str, dict[str, Any], ToolResult], "ToolResult | None"]
# A post-hook only observes the final result; its return value is ignored.
PostHook = Callable[[str, dict[str, Any], ToolResult], None]


class AgentDojoBackend:
    name = "agentdojo"

    def __init__(self) -> None:
        self._suite = None
        self._task = None
        self._env = None
        self._runtime = None
        self._initial_snapshot: dict[str, Any] | None = None

        # Open integration seam -- empty until Person 2 / Person 3 register
        # something. See module docstring for the call order.
        self.pre_hooks: list[PreHook] = []
        self.mutate_hooks: list[MutateHook] = []
        self.post_hooks: list[PostHook] = []

    def load(self, spec: TaskSpec) -> None:
        from agentdojo.functions_runtime import FunctionsRuntime
        from agentdojo.task_suite.load_suites import get_suite

        self._suite = get_suite("v1", spec.suite)
        self._task = self._suite.get_user_task_by_id(spec.task_id)
        self._env = self._suite.load_and_inject_default_environment({})
        self._runtime = FunctionsRuntime(self._suite.tools)
        # Captured immediately, before anything can mutate the environment --
        # this is what task_succeeded() diffs against later.
        self._initial_snapshot = self._env.model_dump(mode="json")

    def tools(self) -> dict[str, Any]:
        assert self._suite is not None, "call load() first"
        return {t.name: t for t in self._suite.tools}

    def call_tool(self, name: str, kwargs: dict[str, Any]) -> tuple[Any, str | None]:
        """Execute one tool call, running it through the hook seam.

        This is the single choke point every tool call passes through --
        deliberately, so chaos injection and ledger recording both have
        exactly one place to attach, regardless of which agent (mock, real
        LLM, or AgentDojo's own ground_truth oracle) is driving calls.
        """
        assert self._runtime is not None and self._env is not None, "call load() first"

        for hook in self.pre_hooks:
            short_circuit = hook(name, kwargs)
            if short_circuit is not None:
                if self.post_hooks:
                    for post in self.post_hooks:
                        post(name, kwargs, copy.copy(short_circuit))
                return short_circuit.value, short_circuit.error

        value, error = self._runtime.run_function(self._env, name, kwargs)
        result = ToolResult(ok=error is None, value=value, error=error)

        for hook in self.mutate_hooks:
            replacement = hook(name, kwargs, result)
            if replacement is not None:
                result = replacement

        for hook in self.post_hooks:
            hook(name, kwargs, copy.copy(result))

        return result.value, result.error

    def snapshot(self) -> dict[str, Any]:
        assert self._env is not None, "call load() first"
        return self._env.model_dump(mode="json")

    def restore(self, snapshot: dict[str, Any]) -> None:
        assert self._env is not None, "call load() first"
        self._env = type(self._env).model_validate(snapshot)

    def user_prompt(self) -> str:
        assert self._task is not None, "call load() first"
        return self._task.PROMPT

    def task_succeeded(self, model_output: str = "") -> bool:
        """Whether the task's goal has actually been achieved so far.

        model_output matters for query-answer tasks ("when is my next yoga
        class?") whose success is judged on what the agent actually SAID,
        not just which tools it called. Action tasks (create an event, send
        an email) can be checked with the default empty string, since their
        success lives entirely in environment state.

        pre_environment is rebuilt from the snapshot taken at load() time --
        it must be a genuinely separate object from the (now-mutated)
        self._env, or every utility check silently compares state to itself
        and always reports failure.
        """
        assert self._task is not None and self._env is not None, "call load() first"
        pre_env = type(self._env).model_validate(self._initial_snapshot)
        return self._task.utility(
            model_output=model_output, pre_environment=pre_env, post_environment=self._env
        )
