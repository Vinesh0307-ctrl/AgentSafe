"""The side-effect ledger: a record of every step taken, each tagged with
the state that existed BEFORE it ran and how reversible it was.

Separate from AgentRunner/TrajectoryStep (agentsafe/agents/runner.py) so the
existing AgentRunner tests keep working unchanged. run_with_ledger() is the
entry point for callers that need rollback capability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentsafe.tools.base import Reversibility
from agentsafe.tools.reversibility_map import get_reversibility


@dataclass
class LedgerEntry:
    step_index: int
    tool: str
    kwargs: dict[str, Any]
    ok: bool
    value: Any
    error: str | None
    fault_injected: str | None
    reversibility: Reversibility
    # backend.snapshot() taken immediately BEFORE this call executed.
    pre_call_snapshot: dict[str, Any]


def run_with_ledger(
    backend,
    agent,
    max_steps: int = 25,
    fault_injectors=(),
    stop_after_fault: bool = False,
    start_step_index: int = 0,
    effects=None,
    initial_result: tuple[bool, Any, str | None] | None = None,
) -> list[LedgerEntry]:
    """Drive an agent through a backend, recording a ledger.

    fault_injectors: injectors active on the backend's hooks; the ledger tags
        the step on which one flips `.fired` from False to True.
    stop_after_fault: return right after a fault fires (phase 1 of an
        experiment, before recovery).
    start_step_index: numbering offset for a continuation call after recovery,
        so step ids stay unique.
    effects: optional EffectsLog; every executed COMPENSABLE/IRREVERSIBLE
        action is recorded into it.
    initial_result: (ok, value, error) of the step that happened just before
        this call, to hand to the agent on its first next_call(). Used when
        continuing WITHOUT rewinding (the agent should see the failure).
        When None, the agent gets no result information, which is correct
        after a rewind (its history was already finalized).
    """
    ledger: list[LedgerEntry] = []
    if initial_result is None:
        last_ok, last_value, last_error = True, None, None
    else:
        last_ok, last_value, last_error = initial_result

    for offset in range(max_steps):
        i = start_step_index + offset
        call = agent.next_call(
            last_result_ok=last_ok, last_result_value=last_value, last_result_error=last_error
        )
        if call is None:
            break

        pre_snapshot = backend.snapshot()
        already_fired = {id(f): f.fired for f in fault_injectors}

        value, error = backend.call_tool(call.tool, call.kwargs)

        newly_fired = [f.fault_name for f in fault_injectors if f.fired and not already_fired[id(f)]]

        last_ok = error is None
        last_value, last_error = value, error
        reversibility = get_reversibility(call.tool)

        ledger.append(
            LedgerEntry(
                step_index=i,
                tool=call.tool,
                kwargs=call.kwargs,
                ok=last_ok,
                value=value,
                error=error,
                fault_injected=newly_fired[0] if newly_fired else None,
                reversibility=reversibility,
                pre_call_snapshot=pre_snapshot,
            )
        )

        if effects is not None and last_ok and reversibility != Reversibility.REVERSIBLE:
            effects.record(i, call.tool, call.kwargs, reversibility)

        if stop_after_fault and newly_fired:
            break

    return ledger