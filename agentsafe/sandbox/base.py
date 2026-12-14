from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from agentsafe.tools.base import Tool


@dataclass
class TaskSpec:
    """Identifies one concrete task to run inside a backend."""

    backend: str
    suite: str
    task_id: str
    prompt: str = ""


@runtime_checkable
class SandboxBackend(Protocol):
    """Everything the rest of the system needs from an execution environment."""

    name: str

    def load(self, spec: TaskSpec) -> None: ...

    def tools(self) -> dict[str, Tool]: ...

    def call_tool(self, name: str, kwargs: dict[str, Any]) -> tuple[Any, str | None]:
        """Execute one tool call against live state. Returns (value, error)."""
        ...

    def snapshot(self) -> dict[str, Any]: ...

    def restore(self, snapshot: dict[str, Any]) -> None: ...

    def user_prompt(self) -> str: ...

    def task_succeeded(self) -> bool: ...
