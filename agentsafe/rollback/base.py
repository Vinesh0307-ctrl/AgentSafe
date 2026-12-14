from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from agentsafe.rollback.ledger import LedgerEntry


@dataclass
class RollbackOutcome:
    strategy: str
    recovered: bool  # could ANY recovery action be taken (False = total refusal)
    restored_to_step: int  # ledger index recovery landed on; -1 = task's initial state
    compensations_applied: list[str] = field(default_factory=list)
    compensated_steps: list[int] = field(default_factory=list)  # ledger step_index of each compensated step
    snapshot_restored: bool = False  # did backend.restore() run (wipes env state)
    irreversible_barrier_hit: bool = False
    retry_only: bool = False  # True = no state change, agent just retries the failed call
    cost_steps: int = 0  # how many completed steps' worth of progress were discarded


class RollbackStrategy(Protocol):
    name: str

    def recover(self, backend, ledger: list[LedgerEntry], fault_step_index: int) -> RollbackOutcome: ...