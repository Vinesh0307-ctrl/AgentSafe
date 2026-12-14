"""The external-effects log: what actually happened in the REAL WORLD,
independent of what the sandbox's state snapshots remember.

Why this exists: backend.restore() overwrites the whole sandbox environment,
so inside the sandbox it silently "un-sends" emails and "un-creates" events
that, in a real system, other people already saw. Without this log every
snapshot-based strategy looks perfectly safe, and the experiment cannot
distinguish strategies on harm. This log is deliberately NOT touched by
restore(), so it keeps the truth.

Every executed (ok) action that is COMPENSABLE or IRREVERSIBLE is recorded.
After recovery and retry we count:

- orphaned effects:   real-world effects the environment state no longer
                      accounts for (rolled back by a snapshot restore, or
                      compensated locally but still externally visible).
- duplicate effects:  the same real-world action performed more than once
                      (e.g. a retry re-sent an email).
- irreversible orphans: orphans that nothing can ever clean up.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from agentsafe.tools.base import Reversibility

#: Tools whose effect other people SEE. Even if our compensator removes our
#: own record of them (delete_email), the world still received them -- so
#: a "compensated" send_email is still a real-world effect.
EXTERNALLY_VISIBLE = {"send_email"}


@dataclass
class Effect:
    step_index: int
    tool: str
    key: str
    reversibility: Reversibility
    compensated: bool = False
    discarded: bool = False  # env state of this effect was wiped by a snapshot restore


class EffectsLog:
    def __init__(self) -> None:
        self.effects: list[Effect] = []

    def record(self, step_index: int, tool: str, kwargs: dict, reversibility: Reversibility) -> None:
        key = tool + "|" + json.dumps(kwargs, sort_keys=True, default=str)
        self.effects.append(Effect(step_index, tool, key, reversibility))

    def apply_outcome(self, outcome) -> None:
        """Update the log with what a rollback strategy just did."""
        for step in outcome.compensated_steps:
            for e in self.effects:
                if e.step_index == step:
                    e.compensated = True
        if outcome.snapshot_restored:
            start = outcome.restored_to_step if outcome.restored_to_step >= 0 else 0
            for e in self.effects:
                if e.step_index >= start and not e.compensated:
                    e.discarded = True

    @staticmethod
    def _still_real(e: Effect) -> bool:
        return (not e.compensated) or e.tool in EXTERNALLY_VISIBLE

    def orphaned(self) -> list[Effect]:
        return [e for e in self.effects if self._still_real(e) and (e.discarded or e.compensated)]

    def duplicate_count(self) -> int:
        counts: dict[str, int] = {}
        for e in self.effects:
            if self._still_real(e):
                counts[e.key] = counts.get(e.key, 0) + 1
        return sum(c - 1 for c in counts.values() if c > 1)

    def summary(self) -> dict:
        orphans = self.orphaned()
        dups = self.duplicate_count()
        irrev = sum(1 for e in orphans if e.reversibility == Reversibility.IRREVERSIBLE)
        return {
            "orphaned_effects": len(orphans),
            "duplicate_effects": dups,
            "irreversible_orphans": irrev,
            "harm": len(orphans) + dups,
        }