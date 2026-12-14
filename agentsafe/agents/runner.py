"""Drives an agent through a sandbox backend, one tool call at a time.

This is deliberately small and dumb right now: no chaos injection, no
rollback. It's the harness those two will eventually wrap -- the chaos
engine attaches to backend.pre_hooks/post_hooks (see agentdojo_backend.py),
and the rollback manager will sit between AgentRunner.run() steps, deciding
when to call backend.snapshot()/restore() and agent.rewind_to(). None of that
exists yet. This file only proves an agent can drive a real task to
completion through the sandbox.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class Agent(Protocol):
    """Anything with this shape can be driven by AgentRunner -- MockAgent
    satisfies it today; a real LLM-backed agent would too, later."""

    def next_call(
        self,
        last_result_ok: bool = True,
        last_result_value: Any = None,
        last_result_error: str | None = None,
    ): ...


@dataclass
class TrajectoryStep:
    """One executed step, kept for later inspection (and, eventually, for
    the side-effect ledger to build on)."""

    tool: str
    kwargs: dict[str, Any]
    ok: bool
    value: Any
    error: str | None


class AgentRunner:
    """Runs an agent's planned calls through a backend until it stops
    proposing calls or a step limit is hit."""

    def __init__(self, backend, agent: Agent) -> None:
        self.backend = backend
        self.agent = agent

    def run(self, max_steps: int = 25) -> list[TrajectoryStep]:
        trajectory: list[TrajectoryStep] = []
        last_ok = True
        last_value: Any = None
        last_error: str | None = None

        for _ in range(max_steps):
            call = self.agent.next_call(
                last_result_ok=last_ok,
                last_result_value=last_value,
                last_result_error=last_error,
            )
            if call is None:
                break

            value, error = self.backend.call_tool(call.tool, call.kwargs)
            last_ok = error is None
            last_value = value
            last_error = error

            trajectory.append(
                TrajectoryStep(
                    tool=call.tool, kwargs=call.kwargs, ok=last_ok, value=value, error=error
                )
            )

        return trajectory
