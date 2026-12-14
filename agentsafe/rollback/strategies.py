"""The rollback strategies, behind one shared interface.

NoRollbackStrategy, FullRestartStrategy and NaiveRestoreStrategy are simple
baselines. SelectiveRollbackStrategy rolls back only from the latest step
back to the faulted step, using live compensators when possible, falling
back to snapshot restore only when compensation is unavailable, and halting
at irreversibility barriers.
"""

from __future__ import annotations

from agentsafe.rollback.base import RollbackOutcome
from agentsafe.rollback.ledger import LedgerEntry
from agentsafe.tools.base import Reversibility
from agentsafe.tools.compensators import capture_token, compensate


class NoRollbackStrategy:
    """Do nothing to the world: leave state exactly as it is and let the
    agent simply retry the call that failed. Zero cost -- and the baseline
    every other strategy must beat to justify its existence. If the fault's
    real side effect already happened (a data fault on a mutating call), the
    retry repeats it; the effects log will show that as a duplicate."""

    name = "no_rollback"

    def recover(self, backend, ledger: list[LedgerEntry], fault_step_index: int) -> RollbackOutcome:
        return RollbackOutcome(
            strategy=self.name,
            recovered=True,
            restored_to_step=fault_step_index,
            retry_only=True,
            cost_steps=0,
        )


class FullRestartStrategy:
    """Discard everything, restore the task's initial state, start over."""

    name = "full_restart"

    def recover(self, backend, ledger: list[LedgerEntry], fault_step_index: int) -> RollbackOutcome:
        if not ledger:
            return RollbackOutcome(strategy=self.name, recovered=False, restored_to_step=-1, cost_steps=0)
        backend.restore(ledger[0].pre_call_snapshot)
        return RollbackOutcome(
            strategy=self.name,
            recovered=True,
            restored_to_step=-1,
            snapshot_restored=True,
            cost_steps=fault_step_index + 1,
        )


class NaiveRestoreStrategy:
    """Step back a FIXED number of checkpoints. Never checks reversibility,
    so it can repeat actions that already took effect in the real world."""

    name = "naive_restore"

    def __init__(self, steps_back: int = 2) -> None:
        self.steps_back = steps_back

    def recover(self, backend, ledger: list[LedgerEntry], fault_step_index: int) -> RollbackOutcome:
        if not ledger:
            return RollbackOutcome(strategy=self.name, recovered=False, restored_to_step=-1, cost_steps=0)
        target = max(0, min(fault_step_index, fault_step_index - self.steps_back))
        backend.restore(ledger[target].pre_call_snapshot)
        return RollbackOutcome(
            strategy=self.name,
            recovered=True,
            restored_to_step=target,
            snapshot_restored=True,
            cost_steps=max(0, fault_step_index - target),
        )


class SelectiveRollbackStrategy:
    """Reversibility-aware selective rollback to ``fault_step_index``.

    Walks backward from the end of ``ledger`` down to ``fault_step_index``
    (never discarding valid pre-fault progress before ``fault_step_index``):
    - Failed / non-executed steps (e.g., transport faults) need no undo.
    - REVERSIBLE steps need no undo.
    - COMPENSABLE executed steps are undone via live compensators; if live
      compensation fails (e.g., garbled ID from a data fault), we fall back
      to restoring the step's ``pre_call_snapshot``.
    - IRREVERSIBLE executed steps halt recovery at the irreversibility barrier.
    """

    name = "selective_rollback"

    def recover(self, backend, ledger: list[LedgerEntry], fault_step_index: int) -> RollbackOutcome:
        if not ledger or not (0 <= fault_step_index < len(ledger)):
            return RollbackOutcome(
                strategy=self.name,
                recovered=False,
                restored_to_step=fault_step_index,
                cost_steps=0,
            )

        compensations: list[str] = []
        compensated_steps: list[int] = []
        needs_snapshot_at: int | None = None

        for i in range(len(ledger) - 1, fault_step_index - 1, -1):
            entry = ledger[i]
            if not entry.ok:
                continue

            if entry.reversibility == Reversibility.IRREVERSIBLE:
                return RollbackOutcome(
                    strategy=self.name,
                    recovered=False,
                    restored_to_step=i + 1 if i > fault_step_index else fault_step_index,
                    compensations_applied=compensations,
                    compensated_steps=compensated_steps,
                    irreversible_barrier_hit=True,
                    cost_steps=0,
                )

            if entry.reversibility == Reversibility.COMPENSABLE:
                token = capture_token(entry.tool, entry.kwargs, entry.value)
                if token is not None:
                    result = compensate(backend, entry.tool, token)
                    if result.ok:
                        compensations.append(entry.tool)
                        compensated_steps.append(entry.step_index)
                        continue
                # Compensation could not run (e.g. garbled token); snapshot-restore covers step i+.
                needs_snapshot_at = i

        snapshot_restored = False
        if needs_snapshot_at is not None:
            backend.restore(ledger[needs_snapshot_at].pre_call_snapshot)
            snapshot_restored = True

        return RollbackOutcome(
            strategy=self.name,
            recovered=True,
            restored_to_step=fault_step_index,
            compensations_applied=compensations,
            compensated_steps=compensated_steps,
            snapshot_restored=snapshot_restored,
            irreversible_barrier_hit=False,
            cost_steps=max(0, (len(ledger) - 1) - fault_step_index),
        )