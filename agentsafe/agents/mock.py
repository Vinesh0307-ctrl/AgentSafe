"""Deterministic scripted mock agent.

Build and debug against this before ever pointing a real LLM at the sandbox:
a fixed script means a bug shows up as a reproducible, bisectable failure
instead of "different every run."
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ScriptedCall:
    """One planned tool call in a scripted trajectory."""

    tool: str
    kwargs: dict[str, Any] = field(default_factory=dict)
    # If set, used instead whenever the previous call returned an error.
    on_error: "ScriptedCall | None" = None


class MockAgent:
    """Replays a fixed sequence of tool calls, with simple error branching."""

    def __init__(self, script: list[ScriptedCall], max_retries: int = 1) -> None:
        self.script = script
        self.max_retries = max_retries
        self._cursor = 0
        self._retries = 0

    def reset(self) -> None:
        self._cursor = 0
        self._retries = 0

    def rewind_to(self, step: int) -> None:
        """Called by the rollback manager after restoring a checkpoint --
        moves the agent's own execution pointer back, not just the world."""
        self._cursor = max(0, step)
        self._retries = 0

    def retry_last(self) -> None:
        """Re-propose the call that was just handed out, WITHOUT touching the
        environment. Used by the no_rollback baseline: the world stays as it
        is and the agent just tries the failed call again."""
        self._cursor = max(0, self._cursor - 1)
        self._retries = 0

    @property
    def step(self) -> int:
        return self._cursor

    def next_call(
            self,
            last_result_ok: bool = True,
            last_result_value: Any = None,
            last_result_error: str | None = None,
    ) -> "ScriptedCall | None":
        if self._cursor >= len(self.script):
            return None

        planned = self.script[self._cursor]

        if not last_result_ok and planned.on_error and self._retries < self.max_retries:
            self._retries += 1
            return planned.on_error

        self._retries = 0
        self._cursor += 1
        return planned

    @classmethod
    def from_ground_truth(cls, calls) -> "MockAgent":
        """Build a MockAgent that replays an AgentDojo task's oracle-correct
        call sequence -- convenient for tests that need a "correct" agent
        without any real LLM involved."""
        return cls([ScriptedCall(tool=c.function, kwargs=c.args) for c in calls])
