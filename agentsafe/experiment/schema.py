"""One row per (task, fault, strategy) run -- the dataset the auto-selection
model trains on. Keep it append-only and stable: changing field meanings
after data collection starts silently corrupts what's already logged.

Column groups:
  identity     task_id, fault_type, strategy
  FEATURES     task_category, task_length, fault_family, fault_step_index,
               fault_tool, fault_tool_reversibility, pre_fault_*  (known at
               the moment the fault hits -- what an auto-selector could see)
  OUTCOMES     recovered, task_succeeded_after_recovery, cost_steps,
               retry_steps, state_matches_clean_run, orphaned_effects, duplicate_effects,
               irreversible_orphans, harm, irreversible_barrier_hit,
               compensations_applied  (what each strategy actually produced)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class RunResult:
    task_id: str
    fault_type: str
    strategy: str

    # --- features ---
    task_category: str = ""
    task_length: int = 0
    fault_family: str = ""
    fault_occurrence: int = 0
    fault_fired: bool = False
    fault_step_index: int = -1
    fault_tool: str = ""
    fault_tool_reversibility: str = ""
    pre_fault_steps: int = 0
    pre_fault_reversible: int = 0
    pre_fault_compensable: int = 0
    pre_fault_irreversible: int = 0

    # --- outcomes ---
    recovered: bool = False
    irreversible_barrier_hit: bool = False
    compensations_applied: int = 0
    cost_steps: int = 0
    retry_steps: int = 0
    task_succeeded_after_recovery: bool = False
    state_matches_clean_run: bool = False  # rollback fidelity: final state identical to a fault-free run
    orphaned_effects: int = 0
    duplicate_effects: int = 0
    irreversible_orphans: int = 0
    harm: int = 0

    crashed: bool = False
    crash_message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)