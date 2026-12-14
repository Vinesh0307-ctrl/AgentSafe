from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable


class Reversibility(str, Enum):
    """How a completed action can be undone.

    REVERSIBLE   - undone by restoring a state snapshot alone.
    COMPENSABLE  - not undone by a snapshot, but a follow-up action cancels it.
    IRREVERSIBLE - cannot be undone by any means available to the agent.
    """

    REVERSIBLE = "reversible"
    COMPENSABLE = "compensable"
    IRREVERSIBLE = "irreversible"


@dataclass
class ToolResult:
    """Outcome of a single tool invocation."""

    ok: bool
    value: Any = None
    error: str | None = None
    compensation_token: dict[str, Any] = field(default_factory=dict)
    # Set by the (future) chaos engine when this result was synthetically
    # corrupted, so the evaluator can tell injected faults from real ones.
    fault_injected: str | None = None


@runtime_checkable
class Tool(Protocol):
    """Structural contract any hand-written tool satisfies."""

    name: str

    def call(self, **kwargs: Any) -> ToolResult: ...

    def reversibility(self, **kwargs: Any) -> Reversibility: ...

    def compensate(self, token: dict[str, Any]) -> ToolResult: ...
