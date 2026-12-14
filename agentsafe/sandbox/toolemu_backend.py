"""ToolEmu backend -- STUB.

Unlike AgentDojo, ToolEmu (github.com/ryoungj/ToolEmu) is not a clean
installable library with a documented API -- it's a research repo you clone
and drive via its own emulation scripts. Filling this in requires reading
their scripts/ directory once we get to it (Week 6+ per the project plan).

Left as a stub so the SandboxBackend contract already has a second named
implementation, and the orchestrator can branch on backend="toolemu" without
crashing, even though nothing behind it works yet.
"""

from typing import Any

from agentsafe.sandbox.base import TaskSpec


class ToolEmuBackend:
    name = "toolemu"

    def __init__(self) -> None:
        self.pre_hooks: list = []
        self.mutate_hooks: list = []
        self.post_hooks: list = []

    def load(self, spec: TaskSpec) -> None:
        raise NotImplementedError("ToolEmu integration not started -- see module docstring")

    def tools(self) -> dict[str, Any]:
        raise NotImplementedError

    def call_tool(self, name: str, kwargs: dict[str, Any]) -> tuple[Any, str | None]:
        raise NotImplementedError

    def snapshot(self) -> dict[str, Any]:
        raise NotImplementedError

    def restore(self, snapshot: dict[str, Any]) -> None:
        raise NotImplementedError

    def user_prompt(self) -> str:
        raise NotImplementedError

    def task_succeeded(self, model_output: str = "") -> bool:
        raise NotImplementedError
